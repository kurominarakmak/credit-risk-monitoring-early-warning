import { readFile } from "node:fs/promises";
import path from "node:path";
import { DashboardClient, type DashboardData } from "./dashboard-client";

export const dynamic = "force-dynamic";

export default async function DashboardPage() {
  const artifact = path.resolve(process.cwd(), "../artifacts/dashboard.json");
  let data: DashboardData;
  try {
    data = JSON.parse(await readFile(artifact, "utf8")) as DashboardData;
  } catch {
    return (
      <main className="state-page">
        <div className="state-mark" aria-hidden="true">R</div>
        <h1>Monitoring evidence is unavailable</h1>
        <p>The aggregate dashboard file has not been generated.</p>
        <p className="state-recovery">Run the documented Python research pipeline to create artifacts/dashboard.json.</p>
      </main>
    );
  }
  return <DashboardClient data={data} />;
}
