import type {Metadata} from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Vector Index Lab — tune pgvector's HNSW before it ships",
  description:
    "HNSW implemented from the paper and benchmarked in your browser against exact ground truth. Pick a recall/latency operating point on a measured Pareto curve and copy the pgvector or Qdrant settings that produce it."
};

export default function RootLayout({children}: {children: React.ReactNode}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
