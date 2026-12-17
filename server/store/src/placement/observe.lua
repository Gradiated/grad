-- Poll and heartbeat requests can arrive at different replicas. Renew only
-- an existing sighting owned by this credential, never a withdrawn worker.
local info, seen = KEYS[1], KEYS[2]
local id, owner, action, payload = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local now = tonumber(redis.call("TIME")[1])
if action == "observe" then
    redis.call("HSET", info, id, payload)
else
    local current = redis.call("HGET", info, id)
    if not current or cjson.decode(current).owner ~= owner then return 0 end
    if action == "withdraw" then
        redis.call("HDEL", info, id)
        redis.call("ZREM", seen, id)
        return 1
    end
end
redis.call("ZADD", seen, now, id)
-- Bound cleanup per poll. Keep inactive registrations long enough for a
-- slow worker (maximum lease one hour) to heartbeat after the online window.
local stale = redis.call("ZRANGEBYSCORE", seen, "-inf", now - 3600, "LIMIT", 0, 100)
for _, worker in ipairs(stale) do
    redis.call("HDEL", info, worker)
    redis.call("ZREM", seen, worker)
end
if redis.call("ZCARD", seen) > tonumber(ARGV[5]) then
    local oldest = redis.call("ZPOPMIN", seen)
    redis.call("HDEL", info, oldest[1])
end
redis.call("EXPIRE", info, 3600)
redis.call("EXPIRE", seen, 3600)
return 1
