import Scanner from "../Scanner";
import { origin, tools } from "../catalog";
import { notFound } from "next/navigation";
type Props = { params: Promise<{ tool: string }> };
export const dynamicParams = false;
export function generateStaticParams() {
  return tools.map((t) => ({ tool: t.slug }));
}
async function resolve({ params }: Props) {
  const { tool } = await params;
  const match = tools.find((t) => t.slug === tool);
  if (!match) notFound();
  return match;
}
export async function generateMetadata(props: Props) {
  const t = await resolve(props),
    title = t.name + " — Tracengine",
    description = t.description,
    url = origin + "/" + t.slug + "/";
  return {
    title,
    description,
    alternates: { canonical: url },
    openGraph: {
      title,
      description,
      url,
      type: "website",
      siteName: "Tracengine",
    },
    twitter: { card: "summary", title, description },
  };
}
export default async function ToolPage(props: Props) {
  const t = await resolve(props),
    url = origin + "/" + t.slug + "/";
  const structured = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebApplication",
        name: t.name,
        description: t.description,
        url,
        applicationCategory: "UtilitiesApplication",
        operatingSystem: "Web browser",
        offers: { "@type": "Offer", price: "0", priceCurrency: "INR" },
      },
      {
        "@type": "BreadcrumbList",
        itemListElement: [
          {
            "@type": "ListItem",
            position: 1,
            name: "Tracengine",
            item: origin + "/",
          },
          { "@type": "ListItem", position: 2, name: t.name, item: url },
        ],
      },
      {
        "@type": "FAQPage",
        mainEntity: t.faq.map(([q, a]) => ({
          "@type": "Question",
          name: q,
          acceptedAnswer: { "@type": "Answer", text: a },
        })),
      },
    ],
  };
  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(structured).replace(/</g, "\\u003c"),
        }}
      />
      <Scanner tool={t} />
    </>
  );
}
