-- Entries are numbered from 1 without trimming. Expire the whole stream so
-- an evicted prefix can never be mistaken for the start of a response.
local count = redis.call('XLEN', KEYS[1])
local first = tonumber(ARGV[1]) or count + 1
local limit = tonumber(ARGV[2])
local last = first + #ARGV - 4
if first < 1 or first > count + 1 then return -1 end
if last > limit then return -2 end
if last <= count then return 0 end
for seq = count + 1, last do
    redis.call('XADD', KEYS[1], seq .. '-0', 'chunk', ARGV[4 + seq - first])
end
redis.call('EXPIRE', KEYS[1], ARGV[3])
return last - count
