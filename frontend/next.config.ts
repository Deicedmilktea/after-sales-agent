import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Disable gzip compression so Next.js never buffers SSE chunks before flushing.
  compress: false,
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://127.0.0.1:8000/api/:path*",
      },
    ];
  },
};

export default nextConfig;
