local now = tonumber(redis.call("TIME")[1])
local ids = redis.call("ZRANGEBYSCORE", KEYS[2], "(" .. (now - tonumber(ARGV[1])), "+inf")
local workers = {}
for _, id in ipairs(ids) do
    local data = redis.call("HGET", KEYS[1], id)
    if data then table.insert(workers, data) end
end
return workers
