// Suggests extra outing items from a free-text description.
// Gemini first, Groq as fallback. Requires a valid outing token so only people with a link can call it.
const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};
const json = (b: unknown, s = 200) =>
  new Response(JSON.stringify(b), { status: s, headers: { ...CORS, 'Content-Type': 'application/json' } });

const SYSTEM = `أنت مساعد يجهز طلعات عائلية سعودية (شاليه، بحر، بر).
تستلم وصف حر من المنظم وقائمة البنود الموجودة. اقترح فقط البنود الناقصة اللي يفرضها الوصف (أطفال صغار، برد، شوي، مبيت، كبار سن، سباحة...)، ولا تكرر بند موجود ولا قريب منه.
الأقسام: m للرجال، w للنساء والأطفال، all للمشترك.
التصنيفات المسموحة: أكل، مشروبات، ضيافة، مستلزمات، شوي، أطفال، طوارئ، أخرى.
status: buy للي ينشرى عادة (حفاضات، مناديل مبللة، كاكاو)، و have للي غالبًا موجود عند العايلة ويُجاب من البيت (بطانيات، دفايات، ملابس، ألعاب).
رد بـ JSON فقط بهذا الشكل بدون أي نص ثاني:
{"items":[{"name":"اسم قصير","section":"m|w|all","cat":"تصنيف","status":"buy|have","qty":1,"unit":"حبة","price":0,"reason":"سبب قصير"}]}
بحد أقصى 6 بنود، وكميات واقعية لعدد الحضور. price تقدير بالريال السعودي للوحدة، أو 0 إذا ما تعرف أو كان have.`;

async function gemini(prompt: string): Promise<string> {
  const key = Deno.env.get('GEMINI_API_KEY');
  if (!key) throw new Error('no_gemini_key');
  const model = Deno.env.get('GEMINI_MODEL') ?? 'gemini-flash-lite-latest';
  const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: SYSTEM }] },
      contents: [{ role: 'user', parts: [{ text: prompt }] }],
      generationConfig: { responseMimeType: 'application/json', temperature: 0.4 },
    }),
    // a slow Gemini answer falls back to Groq instead of keeping the organizer waiting
    signal: AbortSignal.timeout(12000),
  });
  if (!r.ok) throw new Error(`gemini_${r.status}: ${(await r.text()).slice(0, 200)}`);
  const d = await r.json();
  return d?.candidates?.[0]?.content?.parts?.map((p: { text?: string }) => p.text ?? '').join('') ?? '';
}

async function groq(prompt: string): Promise<string> {
  const key = Deno.env.get('GROQ_API_KEY');
  if (!key) throw new Error('no_groq_key');
  const model = Deno.env.get('GROQ_MODEL') ?? 'openai/gpt-oss-120b';
  const r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
    body: JSON.stringify({
      model,
      temperature: 0.4,
      response_format: { type: 'json_object' },
      messages: [{ role: 'system', content: SYSTEM }, { role: 'user', content: prompt }],
    }),
    signal: AbortSignal.timeout(20000),
  });
  if (!r.ok) throw new Error(`groq_${r.status}: ${(await r.text()).slice(0, 200)}`);
  const d = await r.json();
  return d?.choices?.[0]?.message?.content ?? '';
}

const CATS = ['أكل', 'مشروبات', 'ضيافة', 'مستلزمات', 'شوي', 'أطفال', 'طوارئ', 'أخرى'];
function clean(raw: string) {
  const m = raw.match(/\{[\s\S]*\}/);
  const parsed = JSON.parse(m ? m[0] : raw);
  const items = Array.isArray(parsed?.items) ? parsed.items : [];
  return items.slice(0, 6).map((x: Record<string, unknown>) => ({
    name: String(x.name ?? '').slice(0, 60),
    section: ['m', 'w', 'all'].includes(String(x.section)) ? String(x.section) : 'all',
    cat: CATS.includes(String(x.cat)) ? String(x.cat) : 'أخرى',
    status: x.status === 'have' ? 'have' : 'buy',
    qty: Math.max(1, Math.min(500, Math.round(Number(x.qty) || 1))),
    unit: String(x.unit ?? '').slice(0, 20),
    price: Math.max(0, Math.min(5000, Number(x.price) || 0)),
    reason: String(x.reason ?? '').slice(0, 120),
  })).filter((x: { name: string }) => x.name);
}

Deno.serve(async (req) => {
  if (req.method === 'OPTIONS') return new Response('ok', { headers: CORS });
  if (req.method !== 'POST') return json({ error: 'method' }, 405);
  let body: Record<string, unknown>;
  try { body = await req.json(); } catch { return json({ error: 'bad_json' }, 400); }
  const token = String(body.token ?? '');
  const description = String(body.description ?? '').slice(0, 600).trim();
  if (!token || !description) return json({ error: 'missing' }, 400);

  // only outings that exist may call the model
  const url = Deno.env.get('SUPABASE_URL')!;
  const anon = Deno.env.get('SUPABASE_ANON_KEY')!;
  const chk = await fetch(`${url}/rest/v1/rpc/get_outing`, {
    method: 'POST',
    headers: { apikey: anon, Authorization: `Bearer ${anon}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ p_token: token }),
  });
  if (!chk.ok) return json({ error: 'not_found' }, 404);
  const outing = await chk.json();
  const existing = (outing.items ?? []).map((i: { name: string }) => i.name).slice(0, 120).join('، ');
  const p = outing.params ?? {};
  const prompt = `نوع الطلعة: ${outing.kind === 'chalet' ? 'شاليه' : outing.kind}
الحضور: رجال ${p.men ?? 0}، أولاد فوق 10 ${p.boys ?? 0}، نساء ${p.women ?? 0}، مساعدات ${p.helpers ?? 0}، أطفال من 5 لـ 9 ${p.kids ?? 0}، أطفال تحت 5 (رضع وصغار) ${p.toddlers ?? 0}
البنود الموجودة: ${existing}
وصف المنظم: ${description}`;

  const errors: string[] = [];
  for (const [name, fn] of [['gemini', gemini], ['groq', groq]] as const) {
    try {
      const items = clean(await fn(prompt));
      if (errors.length) console.warn('fallback used', errors);
      return json({ items, provider: name });
    } catch (e) {
      errors.push(String((e as Error).message));
    }
  }
  console.error('suggest failed', errors);
  return json({ error: 'ai_unavailable' }, 502);
});
