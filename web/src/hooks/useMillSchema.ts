"use client";

import { useQuery } from "@tanstack/react-query";
import { apiGet } from "@/lib/api-client";
import type { MillRoute, MillSchemaResponse, GradeTemplate } from "@/lib/types";

export function useMillSchema(mill: MillRoute) {
  return useQuery<MillSchemaResponse>({
    queryKey: ["schema", mill],
    queryFn: () => apiGet<MillSchemaResponse>(`/schema/${mill}`),
    staleTime: 10 * 60_000,
  });
}

export function useGradeTemplates() {
  return useQuery<{ elements: string[]; grades: GradeTemplate[] }>({
    queryKey: ["grade-templates"],
    queryFn: () => apiGet("/templates/grades"),
    staleTime: 30 * 60_000,
  });
}
