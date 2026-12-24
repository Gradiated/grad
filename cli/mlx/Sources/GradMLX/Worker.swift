import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers

// The manager validates and normalizes requests. A connection carries one
// generation, so a client disconnect can never leak tokens into the next turn.
struct Request: Decodable {
    let messages: [[String: String]]
    let max_tokens: Int?
    let temperature: Float?
    let top_p: Float?
    let seed: UInt64?
}

func write(_ event: [String: Any], to client: FileHandle) throws {
    var data = try JSONSerialization.data(withJSONObject: event)
    data.append(10)
    try client.write(contentsOf: data)
}

func serve(_ client: FileHandle, model: ModelContainer, context: Int) async throws {
    defer { try? client.close() }
    // Rust half-closes its write end after the request, including readiness probes.
    guard let data = try client.readToEnd(), !data.isEmpty else { return }
    let request = try JSONDecoder().decode(Request.self, from: data)
    let input = try await model.prepare(input: UserInput(
        messages: request.messages, additionalContext: ["enable_thinking": false]))
    let available = context - input.text.tokens.size
    guard available > 0 else {
        try write(["error": "Prompt exceeds the configured context"], to: client)
        return
    }
    let parameters = GenerateParameters(
        maxTokens: min(request.max_tokens ?? available, available),
        temperature: request.temperature ?? 0.6, topP: request.top_p ?? 1, seed: request.seed)
    let events = try await model.generate(input: input, parameters: parameters)
    for await event in events {
        switch event {
        case .chunk(let text):
            try write(["text": text], to: client)
        case .info(let info):
            let finish: String
            switch info.stopReason {
            case .length: finish = "length"
            case .stop: finish = "stop"
            default: return
            }
            try write(["finish": finish, "prompt": info.promptTokenCount,
                       "generated": info.generationTokenCount,
                       "prompt_ms": info.promptTime * 1000, "generation_ms": info.generateTime * 1000],
                      to: client)
        case .reasoning: continue
        default: try write(["error": "Unsupported model event"], to: client); return
        }
    }
}

func listenLocal(_ path: String) throws -> Int32 {
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    let length = socklen_t(MemoryLayout<sockaddr_un>.size)
    address.sun_len = UInt8(length)
    let bytes = Array(path.utf8) + [UInt8(0)]
    guard bytes.count <= MemoryLayout.size(ofValue: address.sun_path) else {
        throw POSIXError(.ENAMETOOLONG)
    }
    withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { throw POSIXError(.EIO) }
    let result = withUnsafePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, length) }
    }
    guard result == 0, listen(fd, 1) == 0 else { throw POSIXError(.EADDRINUSE) }
    return fd
}

@main
struct Worker {
    static func main() async throws {
        signal(SIGPIPE, SIG_IGN)
        let args = CommandLine.arguments
        guard args.count == 4, let context = Int(args[3]), context > 0 else {
            throw POSIXError(.EINVAL)
        }
        let model = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: args[1], isDirectory: true),
            using: LocalTokenizerLoader())
        let listener = try listenLocal(args[2])
        while true {
            let client = accept(listener, nil, nil)
            if client < 0 && errno == EINTR { continue }
            guard client >= 0 else { throw POSIXError(.EIO) }
            do {
                try await serve(FileHandle(fileDescriptor: client, closeOnDealloc: true),
                                model: model, context: context)
            } catch {
                // A disconnected stream is local to this request.
                FileHandle.standardError.write(Data("MLX request failed\n".utf8))
            }
        }
    }
}
