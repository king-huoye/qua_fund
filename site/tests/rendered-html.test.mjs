import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

async function render(path = "/") {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request(`https://fund-signal-lab.test${path}`, {
      headers: { accept: "text/html", host: "fund-signal-lab.test" },
    }),
    {
      ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) },
    },
    { waitUntil() {}, passThroughOnException() {} },
  );
}

test("server-renders the public fund analysis product", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<html[^>]+lang="zh-CN"/i);
  assert.match(html, /基金量化实验室/);
  assert.match(html, /FUND SIGNAL LAB/);
  assert.match(html, /把基金净值/);
  assert.match(html, /不构成收益承诺、基金推荐或投资建议/);
  assert.doesNotMatch(html, /codex-preview|Your site is taking shape|react-loading-skeleton/i);
});

test("keeps the starter preview removed and exposes the public API", async () => {
  await assert.rejects(access(new URL("../app/_sites-preview", import.meta.url)));

  const [page, layout, packageJson, analyzeRoute] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../package.json", import.meta.url), "utf8"),
    readFile(new URL("../app/api/analyze/route.ts", import.meta.url), "utf8"),
  ]);

  assert.match(page, /FundDashboard/);
  assert.match(layout, /Fund Signal Lab/);
  assert.match(layout, /generateMetadata/);
  assert.match(analyzeRoute, /MAX_FUNDS = 8/);
  assert.doesNotMatch(packageJson, /react-loading-skeleton/);
});
