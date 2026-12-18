import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

async function runWithRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient =
        msg.includes('503') ||
        msg.includes('UNAVAILABLE') ||
        msg.includes('ECONNRESET') ||
        msg.includes('429');
      if (!isTransient || attempt === maxRetries) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 600 * Math.pow(2, attempt)));
    }
  }
  throw lastErr;
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('API_KEY_INVALID') || raw.includes('PERMISSION_DENIED') || raw.includes('403')) {
    return {
      status: 403,
      message:
        'Gemini API authentication failed. Please verify GEMINI_API_KEY in Settings > Secrets.',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return {
      status: 429,
      message:
        'Gemini API rate limit or quota reached. Please wait briefly or check your quota in Settings > Secrets.',
    };
  }
  if (raw.includes('NOT_FOUND') || raw.includes('404')) {
    return {
      status: 404,
      message: 'Requested Gemini model endpoint was not found.',
    };
  }
  return {
    status: 500,
    message: `Unable to generate AI insight: ${raw}`,
  };
}

async function createServerApp() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, referenceDate: '2026-12-01' });
  });

  app.post('/api/ai/executive-summary', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'GEMINI_API_KEY is not configured in environment secrets. Configure it in Settings > Secrets to enable AI executive briefs.',
      });
      return;
    }

    const { context } = req.body as { context?: Record<string, unknown> };
    if (!context || typeof context !== 'object') {
      res.status(400).json({ error: 'Missing analytics summary context payload.' });
      return;
    }

    const systemInstruction =
      'You are an executive people-analytics advisor for Forge Oil and Gas (Calgary, Alberta, Canada). ' +
      'Provide concise, evidence-based workforce insights in plain executive English. ' +
      'Strictly distinguish statistical association from causation. Do not invent numbers not present in the provided metrics. ' +
      'Recommend supportive, constructive retention strategies (never punitive actions). ' +
      'Note that the dataset is synthetic for demonstration purposes.';

    const prompt =
      `Analyze the following filtered Forge Oil and Gas workforce metrics (snapshot reference date: 1 December 2026) ` +
      `and produce an executive brief:\n\n${JSON.stringify(context, null, 2)}`;

    try {
      const interaction = await runWithRetry(() =>
        ai.interactions.create({
          model: 'gemini-4-hydrogen',
          input: prompt,
          system_instruction: systemInstruction,
          generation_config: { thinking_level: 'low' },
          store: false,
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: {
              type: 'object',
              properties: {
                headline: {
                  type: 'string',
                  description: 'One-sentence executive headline summarizing the current workforce situation.',
                },
                keyFindings: {
                  type: 'array',
                  items: { type: 'string' },
                  description: '3 to 4 crisp, quantitative findings grounded in the supplied figures.',
                },
                recommendations: {
                  type: 'array',
                  items: { type: 'string' },
                  description: '3 to 4 supportive retention and operational workload recommendations.',
                },
                caveat: {
                  type: 'string',
                  description: 'Brief note distinguishing association from causation and noting synthetic demo data.',
                },
              },
              required: ['headline', 'keyFindings', 'recommendations', 'caveat'],
            },
          },
        }),
      );

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: 'Gemini returned an empty response.' });
        return;
      }
      const parsed = JSON.parse(rawText);
      res.json(parsed);
    } catch (err: unknown) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/ai/simulator-explanation', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'GEMINI_API_KEY is not configured in environment secrets. Configure it in Settings > Secrets to enable AI scenario explanations.',
      });
      return;
    }

    const { payload } = req.body as { payload?: Record<string, unknown> };
    if (!payload || typeof payload !== 'object') {
      res.status(400).json({ error: 'Missing simulation payload.' });
      return;
    }

    const systemInstruction =
      'You are an HR strategy and workforce analytics advisor for Forge Oil and Gas (Calgary, Alberta, Canada). ' +
      'Explain individual hypothetical attrition model predictions in clear, supportive, plain business language. ' +
      'Never invent exact resignation dates or unsupported time windows. Distinguish statistical association from causation. ' +
      'Emphasize that this simulation applies strictly to hypothetical profiles for supportive retention planning.';

    const prompt =
      `Translate the following hypothetical employee attrition simulation result into plain business guidance:\n\n` +
      `${JSON.stringify(payload, null, 2)}`;

    try {
      const interaction = await runWithRetry(() =>
        ai.interactions.create({
          model: 'gemini-4-hydrogen',
          input: prompt,
          system_instruction: systemInstruction,
          generation_config: { thinking_level: 'low' },
          store: false,
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: {
              type: 'object',
              properties: {
                summary: {
                  type: 'string',
                  description: '2 to 3 sentence plain-language summary of the retention outlook across supported horizons.',
                },
                driverNarrative: {
                  type: 'string',
                  description: 'Concise explanation of how the main workplace factors shape this model estimate.',
                },
                actionPlan: {
                  type: 'array',
                  items: { type: 'string' },
                  description: '2 to 3 supportive, practical manager or HR retention actions.',
                },
                ethicalBoundary: {
                  type: 'string',
                  description: 'Brief reminder that predictions reflect hypothetical profiles for supportive retention planning only.',
                },
              },
              required: ['summary', 'driverNarrative', 'actionPlan', 'ethicalBoundary'],
            },
          },
        }),
      );

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: 'Gemini returned an empty response.' });
        return;
      }
      const parsed = JSON.parse(rawText);
      res.json(parsed);
    } catch (err: unknown) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Forge Workforce Intelligence server listening on http://0.0.0.0:${PORT}`);
  });
}

createServerApp().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
