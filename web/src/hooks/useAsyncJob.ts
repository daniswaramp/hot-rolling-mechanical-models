"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { apiGet, apiPost, apiPostForm } from "@/lib/api-client";
import type { JobStatusResponse } from "@/lib/types";
import { useScheduleStore } from "@/store/scheduleStore";

export function useAsyncJob<TResult = any>(cacheKey?: string) {
  const cached = useScheduleStore((s) => (cacheKey ? (s.tabCache[cacheKey] as TResult | undefined) : undefined));
  const setTabCache = useScheduleStore((s) => s.setTabCache);
  const setComputeStatus = useScheduleStore((s) => s.setComputeStatus);

  const [status, setStatus] = useState<"idle" | "pending" | "running" | "succeeded" | "failed">(
    cached ? "succeeded" : "idle"
  );
  const [result, setResult] = useState<TResult | null>(cached ?? null);
  const [error, setError] = useState<string | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cancelledRef = useRef(false);

  const cleanup = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    if (pollRef.current) clearTimeout(pollRef.current);
    timerRef.current = null;
    pollRef.current = null;
  }, []);

  useEffect(() => () => cleanup(), [cleanup]);

  const pollUntilDone = useCallback(
    async (jobId: string) => {
      if (cancelledRef.current) return;
      try {
        const res = await apiGet<JobStatusResponse<TResult>>(`/jobs/${jobId}`);
        setComputeStatus("warm", null);
        if (res.status === "succeeded") {
          cleanup();
          setStatus("succeeded");
          setResult(res.result);
          setError(null);
          if (cacheKey && res.result) setTabCache(cacheKey, res.result);
        } else if (res.status === "failed") {
          cleanup();
          setStatus("failed");
          setError(res.error || "Job failed");
        } else {
          setStatus(res.status);
          pollRef.current = setTimeout(() => pollUntilDone(jobId), 1500);
        }
      } catch (err: any) {
        cleanup();
        setStatus("failed");
        setError(err?.message || "Failed to poll job status");
      }
    },
    [cacheKey, cleanup, setComputeStatus, setTabCache]
  );

  const runJson = useCallback(
    async (path: string, body: unknown) => {
      cleanup();
      cancelledRef.current = false;
      setStatus("pending");
      setError(null);
      setElapsedSec(0);
      const t0 = Date.now();
      timerRef.current = setInterval(() => {
        setElapsedSec(Math.floor((Date.now() - t0) / 1000));
      }, 500);

      try {
        const { job_id } = await apiPost<{ job_id: string }>(`${path}`, body);
        setComputeStatus("warm", null);
        setStatus("running");
        await pollUntilDone(job_id);
      } catch (err: any) {
        cleanup();
        setStatus("failed");
        setError(err?.message || "Submission failed");
      }
    },
    [cleanup, pollUntilDone, setComputeStatus]
  );

  const runForm = useCallback(
    async (path: string, formData: FormData) => {
      cleanup();
      cancelledRef.current = false;
      setStatus("pending");
      setError(null);
      setElapsedSec(0);
      const t0 = Date.now();
      timerRef.current = setInterval(() => {
        setElapsedSec(Math.floor((Date.now() - t0) / 1000));
      }, 500);

      try {
        const { job_id } = await apiPostForm<{ job_id: string }>(`${path}`, formData);
        setComputeStatus("warm", null);
        setStatus("running");
        await pollUntilDone(job_id);
      } catch (err: any) {
        cleanup();
        setStatus("failed");
        setError(err?.message || "Upload submission failed");
      }
    },
    [cleanup, pollUntilDone, setComputeStatus]
  );

  const cancel = useCallback(() => {
    cancelledRef.current = true;
    cleanup();
    setStatus(result ? "succeeded" : "idle");
  }, [cleanup, result]);

  return {
    status,
    isRunning: status === "pending" || status === "running",
    result,
    error,
    elapsedSec,
    runJson,
    runForm,
    cancel,
    setResult,
  };
}
