import { origin, tools } from "./catalog";
export const dynamic = "force-static";
export default function sitemap() {
  return [origin + "/", ...tools.map((t) => origin + "/" + t.slug + "/")].map(
    (url) => ({ url }),
  );
}
