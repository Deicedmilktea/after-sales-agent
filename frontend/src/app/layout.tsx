import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "电商智能售后履约与工单 Agent 工作台",
  description:
    "Qwen3-4B-Instruct-2507 QLoRA + LangGraph + 11 可验证工具链 + tau-bench 400 题对照工作台",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
