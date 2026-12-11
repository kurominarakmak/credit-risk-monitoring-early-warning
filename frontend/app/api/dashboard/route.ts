import { readFile } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET() {
  const artifact = path.resolve(process.cwd(), "../artifacts/dashboard.json");
  try {
    const data = JSON.parse(await readFile(artifact, "utf8"));
    return NextResponse.json(data, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return NextResponse.json(
      {
        error: "Dashboard evidence has not been generated yet.",
        recovery: "Run the documented Python research pipeline to create artifacts/dashboard.json.",
      },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }
}
