import "./globals.css";

export const metadata = {
  title: "Retail Demand Forecasting",
  description: "SKU-store hierarchical demand forecast with confidence band",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
