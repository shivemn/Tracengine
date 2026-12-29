import Scanner from "./Scanner";
import { origin, tools } from "./catalog";
const title = "Tracengine — Image, code and document analysis";
const description =
  "Check files for AI signals and edits, compare versions and review the evidence. Inspect images, code and documents without creating an account.";
export const metadata = {
  title,
  description,
  alternates: { canonical: "/" },
  openGraph: {
    title,
    description,
    url: origin,
    siteName: "Tracengine",
    type: "website",
  },
};
export default function Home() {
  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify({
            "@context": "https://schema.org",
            "@type": "WebSite",
            name: "Tracengine",
            url: origin,
            description,
            hasPart: tools.map((t) => ({
              "@type": "WebPage",
              name: t.name,
              url: origin + "/" + t.slug + "/",
            })),
          }).replace(/</g, "\\u003c"),
        }}
      />
      <Scanner />
    </>
  );
}
