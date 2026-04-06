import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mario Inference Dashboard",
  description: "Run real-time Super Mario model inference and view simulation telemetry.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
