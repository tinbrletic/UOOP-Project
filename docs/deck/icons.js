// Render react-icons (Feather set) to base64 PNG data URIs for pptxgenjs.
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Fi = require("react-icons/fi");

const cache = new Map();

async function icon(name, color, size = 256) {
  const key = name + color + size;
  if (cache.has(key)) return cache.get(key);
  const Icon = Fi[name];
  if (!Icon) throw new Error("Unknown icon: " + name);
  let svg = ReactDOMServer.renderToStaticMarkup(
    React.createElement(Icon, { color: "#" + color, size, strokeWidth: 2 })
  );
  // react-icons emits height/width in em; force explicit px so sharp rasterises correctly.
  svg = svg.replace(/height="1em"/, `height="${size}"`).replace(/width="1em"/, `width="${size}"`);
  const buf = await sharp(Buffer.from(svg), { density: 384 })
    .resize(size, size, { fit: "contain", background: { r: 0, g: 0, b: 0, alpha: 0 } })
    .png()
    .toBuffer();
  const uri = "image/png;base64," + buf.toString("base64");
  cache.set(key, uri);
  return uri;
}

module.exports = { icon };
