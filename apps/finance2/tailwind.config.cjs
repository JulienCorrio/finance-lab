const ink = {
  50: '#f5f7f6', 100: '#e8edea', 200: '#d9dfdc', 300: '#c4ccc8',
  400: '#aab4af', 500: '#939d98', 600: '#646f69', 700: '#434c48',
  800: '#303735', 900: '#1e2422', 950: '#131715',
};
const mint = {
  50: '#ebfcf7', 100: '#d5f9ef', 200: '#b2f3e1', 300: '#85ecd3',
  400: '#54dfc3', 500: '#3cc4aa', 600: '#226f61', 700: '#1e5d51',
  800: '#1a493f', 900: '#143a32', 950: '#102d27',
};

module.exports = {
  content: ['./static/index.html', './static/app.js'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      black: '#101312',
      white: '#f3f6f4',
      slate: ink, gray: ink,
      sky: mint, emerald: mint, indigo: mint, purple: mint, fuchsia: mint,
      green: mint, teal: mint, cyan: mint, blue: mint,
      rose: ink, red: ink, amber: ink, orange: ink, yellow: ink,
    },
    extend: {
      fontFamily: { sans: ['-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'sans-serif'] },
    },
  },
};
