import * as Alchemy from "alchemy";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Effect from "effect/Effect";

export default Alchemy.Stack(
  "mappu-web",
  {
    providers: Cloudflare.providers(),
    state: Alchemy.localState(),
  },
  Effect.gen(function* () {
    const site = yield* Cloudflare.Website.EffectUI("Website", {
      name: "mappu",
      memo: {
        include: [
          "src/**",
          "public/**",
          "index.html",
          "vite.config.ts",
          "package.json",
        ],
        lockfile: true,
      },
    });

    return {
      url: site.url,
    };
  }),
);
