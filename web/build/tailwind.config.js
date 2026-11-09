/** Tailwind build config (compiled to a static offline CSS; no CDN at runtime). */
module.exports = {
  content: ["./web/static/index.html", "./web/static/app.js"],
  theme: {
    extend: {
      colors: {
        caramel: "#A3704C",
        "caramel-dark": "#8A5C3C",
        cream: "#FBF9F4",
        espresso: "#2D1E17",
        taupe: "#8C827A",
        card: "#FFFFFF",
        line: "#EDE7DE",
      },
      fontFamily: {
        sans: ["Inconsolata", "ui-monospace", "SFMono-Regular", "monospace"],
        mono: ["Inconsolata", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        soft: "0 1px 3px rgba(45,30,23,0.08), 0 4px 16px rgba(45,30,23,0.06)",
      },
      borderRadius: { xl2: "1rem" },
    },
  },
  plugins: [],
};