import { NextRequest, NextResponse } from "next/server";

const MODAL_BASE = (
  process.env.MODAL_API_URL ||
  process.env.MODAL_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const API_KEY = process.env.HRCM_API_KEY || "";

// Sliding-window IP rate limit for heavy async compute routes (10 requests / 10 min per IP)
const HEAVY_PREFIXES = [
  "optimizer/",
  "batch/score",
  "atlas/build",
  "shadow/update",
  "retrain",
];
const WINDOW_MS = 10 * 60 * 1000;
const MAX_HEAVY_PER_WINDOW = 10;
const ipHits = new Map<string, number[]>();

function isRateLimited(ip: string, subpath: string): boolean {
  if (!HEAVY_PREFIXES.some((p) => subpath.startsWith(p))) return false;
  const now = Date.now();
  const recent = (ipHits.get(ip) || []).filter((t) => now - t < WINDOW_MS);
  if (recent.length >= MAX_HEAVY_PER_WINDOW) {
    ipHits.set(ip, recent);
    return true;
  }
  recent.push(now);
  ipHits.set(ip, recent);
  return false;
}

async function forward(req: NextRequest, pathParts: string[]) {
  const subpath = pathParts.join("/");
  const clientIp =
    req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ||
    req.headers.get("x-real-ip") ||
    "unknown";

  if (req.method === "POST" && isRateLimited(clientIp, subpath)) {
    return NextResponse.json(
      { detail: "Rate limit exceeded for heavy compute jobs (max 10 per 10 minutes). Please wait a few minutes." },
      { status: 429 }
    );
  }

  const targetUrl = new URL(`${MODAL_BASE}/api/v1/${subpath}`);
  req.nextUrl.searchParams.forEach((v, k) => targetUrl.searchParams.append(k, v));

  const headers = new Headers();
  if (API_KEY) headers.set("X-API-Key", API_KEY);

  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);

  let body: BodyInit | undefined;
  if (req.method !== "GET" && req.method !== "HEAD") {
    const ab = await req.arrayBuffer();
    body = ab;
  }

  let upstream: Response;
  try {
    upstream = await fetch(targetUrl.toString(), {
      method: req.method,
      headers,
      body,
      cache: "no-store",
    });
  } catch (err: any) {
    return NextResponse.json(
      { detail: `Compute backend unreachable (${err?.message || "connection error"})` },
      { status: 503 }
    );
  }

  const outHeaders = new Headers();
  const upType = upstream.headers.get("content-type");
  if (upType) outHeaders.set("content-type", upType);
  const upDisp = upstream.headers.get("content-disposition");
  if (upDisp) outHeaders.set("content-disposition", upDisp);

  const data = await upstream.arrayBuffer();
  return new NextResponse(data, {
    status: upstream.status,
    headers: outHeaders,
  });
}

export async function GET(req: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  return forward(req, path || []);
}

export async function POST(req: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  return forward(req, path || []);
}
