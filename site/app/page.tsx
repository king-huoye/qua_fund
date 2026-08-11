import type { Metadata } from "next";
import { FundDashboard } from "./components/FundDashboard";

export const metadata: Metadata = {
  title: "基金量化实验室",
  description:
    "基于公开净值数据的基金趋势、风险、回撤与组合分析工具。",
};

export default function Home() {
  return <FundDashboard />;
}
