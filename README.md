# VisionForge

VisionForge analyzes images for AI-generated content using an in-browser ensemble of image classifiers, and provides text analysis through a Supabase Edge Function.

## Run locally

1. Install Node.js and clone the repository.
2. Install dependencies:

   ```sh
   npm install
   ```

3. Copy `.env.example` to `.env` and fill in the Supabase values. Ask the project owner for these values privately; do not commit `.env`.
4. Start the development server:

   ```sh
   npm run dev
   ```

5. Open [http://localhost:8080](http://localhost:8080).

## Team workflow

Pull the latest changes before starting. Use a separate branch for each feature, then push the branch and open a pull request for review before merging.
