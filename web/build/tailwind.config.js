/** Tailwind build config (compiled to a static offline CSS; no CDN at runtime).
 *
 * "Studio" design: calm light workspace, caramel / cream / espresso palette,
 * Fraunces headings, Inter text, Inconsolata for times and numbers.
 *
 * Rebuild:  npx tailwindcss@3.4.17 -c web/build/tailwind.config.js -i web/build/input.css -o web/static/tailwind.css --minify
 */
module.exports = {
  content: ["./web/static/index.html", "./web/static/app.js", "./web/static/investigate.js",
            "./web/static/experimental.js", "./web/static/player.js", "./web/static/label.js"],
  theme: {
    extend: {
      colors: {
        caramel: "#A3704C",
        "caramel-dark": "#8A5C3C",
        "caramel-soft": "#F3E9DF",
        cream: "#FBF9F4",
        sand: "#F4EFE7",
        espresso: "#2D1E17",
        ink: "#4A3D35",
        taupe: "#6F655D",          // darker than before: readable on cream (5:1)
        "taupe-light": "#8C827A",
        card: "#FFFFFF",
        line: "#EDE7DE",
        "line-strong": "#D9CFC3",
        sage: "#3F5A3C",
        "sage-soft": "#E6ECE3",
        ochre: "#7A5418",
        "ochre-soft": "#F3E6D3",
        clay: "#8E3F2E",
        "clay-soft": "#F6E5DF",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "Segoe UI", "sans-serif"],
        display: ["Fraunces", "Georgia", "serif"],
        mono: ["Inconsolata", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        soft: "0 1px 2px rgba(45,30,23,0.05), 0 8px 24px rgba(45,30,23,0.05)",
        ring: "0 1px 2px rgba(45,30,23,0.06), 0 0 0 1px #EDE7DE",
      },
      borderRadius: { xl2: "1rem" },
    },
  },
  plugins: [],
};
