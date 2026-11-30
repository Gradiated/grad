import type { NotifyBus } from "../cache/index.js";

/**
 * Wake-ups for trainer long-polls (a worker waiting for its next op, a client
 * for an op's result). Subscribes per trainer id on `NotifyBus` (Redis Pub/Sub
 * when `REDIS_URL` is set, or in-process memory otherwise); a waiter re-runs
 * its check on each wake-up and on a safety poll interval. Postgres stays the
 * durable source of truth: the check reads it.
 */

const SAFETY_POLL_MS = 5_000;
const DISCONNECTED_POLL_MS = 1_000;

interface Waiter {
  woke: boolean;
  wake: () => void;
}

export interface TrainerSignals {
  /**
   * The first non-null answer of `check`, re-run on every notification for
   * `trainerId`; null once `timeoutMs` passed without one or `signal` aborts.
   */
  waitFor<T>(
    trainerId: string,
    timeoutMs: number,
    check: () => Promise<T | null>,
    signal?: AbortSignal,
  ): Promise<T | null>;
  /** Ends every wait (they answer null) and removes all subscriptions. */
  close(): Promise<void>;
}

export const createTrainerSignals = (notify: NotifyBus): TrainerSignals => {
  const waiters = new Map<string, Set<Waiter>>();
  const topicUnsubs = new Map<string, () => void>();
  let closed = false;

  const wakeAll = (trainerId: string) => {
    for (const w of waiters.get(trainerId) ?? []) {
      w.woke = true;
      w.wake();
    }
  };

  return {
    waitFor: async (trainerId, timeoutMs, check, signal) => {
      if (signal?.aborted || closed) return null;
      const deadline = Date.now() + timeoutMs;

      const waiter: Waiter = { woke: false, wake: () => undefined };
      const onAbort = () => {
        waiter.woke = true;
        waiter.wake();
      };
      signal?.addEventListener("abort", onAbort, { once: true });

      let set = waiters.get(trainerId);
      if (!set) {
        set = new Set<Waiter>();
        waiters.set(trainerId, set);
        const unsub = notify.subscribe("trainer", trainerId, () => {
          wakeAll(trainerId);
        });
        topicUnsubs.set(trainerId, unsub);
      }
      set.add(waiter);

      try {
        for (;;) {
          if (signal?.aborted || closed) return null;
          let wake = () => undefined as void;
          const woken = new Promise<void>((resolve) => {
            wake = resolve;
          });
          waiter.woke = false;
          waiter.wake = () => wake();

          // Registered before the check, so a notification during it is not lost.
          const answer = await check();
          if (answer !== null) return answer;
          const left = deadline - Date.now();
          if (left <= 0 || closed || signal?.aborted) return null;
          if (!waiter.woke) {
            let timer: NodeJS.Timeout | undefined;
            await Promise.race([
              woken,
              new Promise<void>((resolve) => {
                timer = setTimeout(
                  resolve,
                  Math.min(
                    left,
                    notify.isConnected()
                      ? SAFETY_POLL_MS
                      : DISCONNECTED_POLL_MS,
                  ),
                );
              }),
            ]);
            clearTimeout(timer);
          }
        }
      } finally {
        signal?.removeEventListener("abort", onAbort);
        set.delete(waiter);
        if (set.size === 0) {
          waiters.delete(trainerId);
          const unsub = topicUnsubs.get(trainerId);
          topicUnsubs.delete(trainerId);
          unsub?.();
        }
      }
    },

    close: async () => {
      closed = true;
      for (const id of [...waiters.keys()]) wakeAll(id);
      for (const unsub of topicUnsubs.values()) unsub();
      topicUnsubs.clear();
      waiters.clear();
    },
  };
};
