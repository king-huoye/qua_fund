import { searchFunds } from "@/lib/fund";

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const query = searchParams.get("q")?.trim() ?? "";

  if (!query) {
    return Response.json({ funds: [] });
  }
  if (query.length > 24) {
    return Response.json({ error: "搜索内容过长" }, { status: 400 });
  }

  try {
    const funds = await searchFunds(query);
    return Response.json(
      { funds },
      { headers: { "Cache-Control": "public, max-age=60, s-maxage=300" } },
    );
  } catch (error) {
    return Response.json(
      { error: error instanceof Error ? error.message : "基金搜索暂时不可用" },
      { status: 502 },
    );
  }
}
