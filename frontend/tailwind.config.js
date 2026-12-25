/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        terminal: {
          950: "#05080e",
          900: "#0a101a",
          850: "#0e1624",
          800: "#131d2e",
        },
      },
      fontFamily: {
        mono: ["JetBrains Mono", "IBM Plex Mono", "ui-monospace", "monospace"],
      },
      boxShadow: {
        glow: "0 0 40px rgba(16, 185, 129, 0.08)",
      },
    },
  },
  plugins: [require("@tailwindcss/typography")],
};
