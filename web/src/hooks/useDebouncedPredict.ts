"use client";

import { useEffect, useState } from "react";
import { apiPost } from "@/lib/api-client";
import type { PredictResponse } from "@/lib/types";
import { useScheduleStore } from "@/store/scheduleStore";

export function useDebouncedPredict(alsoFit: string[] = [], includeShap = false, shapTarget?: string) {
  const mill = useScheduleStore((s) => s.mill);
  const engine = useScheduleStore((s) => s.engine);
  const schedule = useScheduleStore((s) => s.schedules[s.mill]);
  const postLaminarAuto = useScheduleStore((s) => s.postLaminarAuto);
  const deliveryCondition = useScheduleStore((s) => s.deliveryCondition);
  const getEffectiveRaw = useScheduleStore((s) => s.getEffectiveRaw);
  const setComputeStatus = useScheduleStore((s) => s.setComputeStatus);

  const [data, setData] = useState<PredictResponse | null>(null);
  const [isFetching, setIsFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const alsoKey = alsoFit.join("|");

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setIsFetching(true);
      setError(null);
      try {
        const raw = getEffectiveRaw(mill);
        const res = await apiPost<PredictResponse>(
          "/predict",
          {
            mill,
            raw,
            engine,
            also_fit: alsoFit,
            include_shap: includeShap,
            shap_target: shapTarget,
          },
          controller.signal
        );
        setData(res);
        setComputeStatus("warm", null);
      } catch (err: any) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Prediction failed");
      } finally {
        if (!controller.signal.aborted) setIsFetching(false);
      }
    }, 350);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mill, engine, schedule, postLaminarAuto, deliveryCondition, alsoKey, includeShap, shapTarget]);

  return { data, isFetching, error };
}
