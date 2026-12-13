import pg from "pg";

// Keep the real client pinned to public. Only test pools carrying a fake
// product schema redirect those two calls to the fixture's own functions.
pg.Pool.prototype.query = new Proxy(pg.Pool.prototype.query, {
  apply(query, pool: pg.Pool, args: unknown[]) {
    const sql = args[0];
    const url = pool.options.connectionString;
    if (url && typeof sql === "string" && sql.includes("public.grad_lookup_")) {
      const options = new URL(url).searchParams.get("options") ?? "";
      const schema = /^-c search_path=(fake_product_[a-f0-9]{16})$/.exec(
        options,
      )?.[1];
      if (schema) {
        args[0] = sql.replace(
          /public\.(grad_lookup_(?:key|member)_v1)\(/,
          `${schema}.$1(`,
        );
      }
    }
    return Reflect.apply(query, pool, args);
  },
});
