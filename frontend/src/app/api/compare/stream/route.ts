import { proxyPostSSE } from "@/lib/sseProxy";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request): Promise<Response> {
  return proxyPostSSE(request, "/api/compare/stream");
}
