import "@fontsource/dm-sans/400.css";
import "@fontsource/dm-sans/500.css";
import "@fontsource/dm-sans/700.css";
import "./style.css";
export const metadata = {
  title: "Tracengine — Inspect images, source code and documents",
  description:
    "Compare image edits, inspect source attribution and review changes to documents in a private, self-hosted workspace.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
