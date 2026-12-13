import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";
import { readdir } from "node:fs/promises";
import path from "path";
import { componentTagger } from "lovable-tagger";

const TEST_IMAGE_EXTENSIONS = new Set([".avif", ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"]);

function benchmarkImagesPlugin() {
  const testImagesDirectory = path.resolve(__dirname, "public", "test-images");

  return {
    name: "benchmark-test-image-list",
    apply: "serve" as const,
    configureServer(server: import("vite").ViteDevServer) {
      server.middlewares.use("/__benchmark/images", (request, response) => {
        if (request.method !== "GET") {
          response.statusCode = 405;
          response.setHeader("Allow", "GET");
          response.end();
          return;
        }

        const listImages = async (label: "real" | "ai") => {
          const directory = path.resolve(testImagesDirectory, label);
          const entries = await readdir(directory, { withFileTypes: true });

          return entries
            .filter((entry) => entry.isFile() && TEST_IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))
            .map((entry) => ({
              name: entry.name,
              url: `/test-images/${label}/${encodeURIComponent(entry.name)}`,
            }))
            .sort((left, right) => left.name.localeCompare(right.name));
        };

        void Promise.all([listImages("real"), listImages("ai")])
          .then(([real, ai]) => {
            response.setHeader("Content-Type", "application/json");
            response.end(JSON.stringify({ real, ai }));
          })
          .catch((error: unknown) => {
            server.config.logger.error("Could not list benchmark test images.", { error });
            response.statusCode = 500;
            response.setHeader("Content-Type", "application/json");
            response.end(JSON.stringify({ error: "Could not read public/test-images folders." }));
          });
      });
    },
  };
}

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => ({
  worker: {
    format: "es",
  },
  optimizeDeps: {
    include: ["@huggingface/transformers"],
  },
  server: {
    host: "::",
    port: 8080,
    watch: {
      ignored: ["**/public/test-images/**"],
    },
  },
  plugins: [
    react(),
    mode === "development" && componentTagger(),
    benchmarkImagesPlugin(),
  ].filter(Boolean),
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
}));
