import type { Store } from "../store/types.js";
import { log } from "../telemetry/log.js";

/**
 * Wake-ups for trainer long-polls (a worker waiting for its next op, a client
 * for an op's result). One LISTEN per replica on `grad_trainers` (migration
 * 0014's triggers NOTIFY the trainer id on every op insert or status change
 * and on close); a waiter re-runs its check on each notification for its
 * trainer, and every few seconds in case one was missed. Postgres stays
 * the source of truth: the check reads it.
 */

const CHANNEL = "grad_trainers";
/**
 * Re-checks while LISTEN is up (a notification is never lost on a live
 * connection; this only bounds a bug) and while it is down. Each idle
 * trainer has a worker and usually a client waiting: at 1 s that was ~3
 * queries/s per idle trainer, 3k/s for 1,000 of them.
 */
const SAFETY_POLL_MS = 5_000;
const UNLISTENED_POLL_MS = 1_000;
const RELISTEN_MS = 1_000;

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
  /** Ends every wait (they answer null) and stops listening. */
  close(): Promise<void>;
}

export const createTrainerSignals = (
  store: Pick<Store, "listen">,
): TrainerSignals => {
  const waiters = new Map<string, Set<Waiter>>();
  let unlisten: (() => Promise<void>) | null = null;
  let starting: Promise<void> | null = null;
  let closed = false;

  const notify = (trainerId: string) => {
    for (const w of waiters.get(trainerId) ?? []) {
      w.woke = true;
      w.wake();
    }
  };

  const listen = (): Promise<void> => {
    if (unlisten || closed) return Promise.resolve();
    starting ??= store
      .listen(CHANNEL, notify, (error) => {
        unlisten = null;
        log("warn", "trainer LISTEN connection lost; re-listening", { error });
        setTimeout(() => void listen(), RELISTEN_MS).unref();
      })
      .then((stop) => {
        unlisten = stop;
      })
      .catch((error: unknown) => {
        // The safety poll still answers every wait, at its pace.
        log("warn", "trainer LISTEN failed; long-polls poll meanwhile", {
          error,
        });
        setTimeout(() => void listen(), RELISTEN_MS).unref();
      })
      .finally(() => {
        starting = null;
      });

    return starting;
  };

  return {
    waitFor: async (trainerId, timeoutMs, check, signal) => {
      if (signal?.aborted) return null;
      if (timeoutMs > 0) await listen();
      const deadline = Date.now() + timeoutMs;
      for (;;) {
        if (signal?.aborted) return null;
        let wake = () => undefined as void;
        const woken = new Promise<void>((resolve) => {
          wake = resolve;
        });
        const waiter: Waiter = { woke: false, wake: () => wake() };
        const onAbort = () => {
          waiter.woke = true;
          waiter.wake();
        };
        signal?.addEventListener("abort", onAbort, { once: true });
        const set = waiters.get(trainerId) ?? new Set<Waiter>();
        set.add(waiter);
        waiters.set(trainerId, set);
        try {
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
                    unlisten ? SAFETY_POLL_MS : UNLISTENED_POLL_MS,
                  ),
                );
              }),
            ]);
            clearTimeout(timer);
          }
        } finally {
          signal?.removeEventListener("abort", onAbort);
          set.delete(waiter);
          if (set.size === 0) waiters.delete(trainerId);
        }
      }
    },

    close: async () => {
      closed = true;
      for (const id of [...waiters.keys()]) notify(id);
      await starting;
      await unlisten?.();
      unlisten = null;
    },
  };
};
