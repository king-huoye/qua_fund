import {
  analyzeFund,
  calculatePortfolio,
  type FundAnalysis,
  type FundInput,
} from "@/lib/fund";

const MAX_FUNDS = 8;

export async function POST(request: Request) {
  let body: { funds?: FundInput[] };
  try {
    body = (await request.json()) as { funds?: FundInput[] };
  } catch {
    return Response.json({ error: "请求格式不正确" }, { status: 400 });
  }

  if (!Array.isArray(body.funds) || body.funds.length === 0) {
    return Response.json({ error: "请至少添加一只基金" }, { status: 400 });
  }
  if (body.funds.length > MAX_FUNDS) {
    return Response.json(
      { error: `一次最多分析 ${MAX_FUNDS} 只基金` },
      { status: 400 },
    );
  }

  const seen = new Set<string>();
  const funds = body.funds.filter((fund) => {
    if (!/^\d{6}$/.test(fund.code) || seen.has(fund.code)) return false;
    seen.add(fund.code);
    return true;
  });

  if (!funds.length) {
    return Response.json({ error: "没有有效的基金代码" }, { status: 400 });
  }

  const settled = await Promise.allSettled(funds.map((fund) => analyzeFund(fund)));
  const results: FundAnalysis[] = [];
  const errors: Array<{ code: string; message: string }> = [];

  settled.forEach((result, index) => {
    if (result.status === "fulfilled") {
      results.push(result.value);
    } else {
      errors.push({
        code: funds[index].code,
        message:
          result.reason instanceof Error ? result.reason.message : "分析失败",
      });
    }
  });

  if (!results.length) {
    return Response.json(
      { error: "当前行情源没有返回可分析的数据", errors },
      { status: 502 },
    );
  }

  return Response.json(
    {
      generatedAt: new Date().toISOString(),
      results,
      errors,
      portfolio: calculatePortfolio(results),
      disclaimer:
        "量化结果基于历史公开净值，仅用于学习与研究，不构成任何投资建议。",
    },
    { headers: { "Cache-Control": "no-store" } },
  );
}
