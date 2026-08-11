import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#11130f",
  colorScheme: "dark",
};

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host = requestHeaders.get("x-forwarded-host") || requestHeaders.get("host");
  const protocol = requestHeaders.get("x-forwarded-proto") || "https";
  const base = host ? new URL(`${protocol}://${host}`) : new URL("https://fund-signal-lab.example");
  const socialImage = new URL("/og.png", base).toString();

  return {
    metadataBase: base,
    title: {
      default: "基金量化实验室 · Fund Signal Lab",
      template: "%s · Fund Signal Lab",
    },
    description:
      "无需登录的公开基金量化工具，从趋势、动能、波动和回撤四个维度分析基金状态。",
    applicationName: "Fund Signal Lab",
    keywords: ["基金量化", "基金分析", "净值", "回撤", "RSI", "MACD", "投资研究"],
    authors: [{ name: "king-huoye" }],
    creator: "king-huoye",
    icons: {
      icon: "/favicon.png",
      shortcut: "/favicon.png",
      apple: "/favicon.png",
    },
    openGraph: {
      type: "website",
      locale: "zh_CN",
      url: base,
      siteName: "Fund Signal Lab",
      title: "基金量化实验室 · Fund Signal Lab",
      description: "把基金净值，拆成可以读懂的信号。",
      images: [{ url: socialImage, width: 1200, height: 630, alt: "基金量化实验室" }],
    },
    twitter: {
      card: "summary_large_image",
      title: "基金量化实验室 · Fund Signal Lab",
      description: "趋势、动能、波动与回撤，一页读懂基金状态。",
      images: [socialImage],
    },
    robots: { index: true, follow: true },
  };
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
