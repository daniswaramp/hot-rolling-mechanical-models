"use client";

import { useCallback, useEffect } from "react";
import { apiGet } from "@/lib/api-client";
import { useScheduleStore } from "@/store/scheduleStore";

export function useModalWarmup() {
  const computeStatus = useScheduleStore((s) => s.computeStatus);
  const computeError = useScheduleStore((s) => s.computeError);
  const setComputeStatus = useScheduleStore((s) => s.setComputeStatus);

  const ping = useCallback(async () => {
    setComputeStatus("waking", null);
    try {
      await apiGet("/health?quick=true");
      setComputeStatus("warm", null);
    } catch (err: any) {
      setComputeStatus("error", err?.message || "Compute unreachable");
    }
  }, [setComputeStatus]);

  useEffect(() => {
    if (computeStatus === "idle") {
      ping();
    }
  }, [computeStatus, ping]);

  return { computeStatus, computeError, retry: ping };
}
