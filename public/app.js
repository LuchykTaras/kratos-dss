// Перемикання вкладок (1, 2, 4, 7)
function focusPart(partNum) {
    const tabs = [
        { num: 1, btn: document.getElementById('btn-part1'), sec: document.getElementById('part-1-section') },
        { num: 2, btn: document.getElementById('btn-part2'), sec: document.getElementById('part-2-section') },
        { num: 4, btn: document.getElementById('btn-part4'), sec: document.getElementById('part-4-section') },
        { num: 7, btn: document.getElementById('btn-part7'), sec: document.getElementById('part-7-section') }
    ];

    tabs.forEach(t => {
        if (!t.btn || !t.sec) return;
        if (t.num === partNum) {
            t.btn.classList.add('active');
            t.sec.style.display = 'block';
        } else {
            t.btn.classList.remove('active');
            t.sec.style.display = 'none';
        }
    });

    if (partNum === 2) {
        renderSlotInputs();
        loadFacts();
    } else if (partNum === 4) {
        loadEngineState();
    } else if (partNum === 7 && typeof oopReset === 'function') {
        oopReset();
    }

    window.scrollTo({ top: 0, behavior: 'smooth' });
}


function updateVal(id) {
    document.getElementById(`val-${id}`).textContent = document.getElementById(id).value;
}

// ==================== ЛОГІКА ЧАСТИНИ 1 ====================
document.getElementById('evaluate-btn').addEventListener('click', async () => {
    const btn = document.getElementById('evaluate-btn');
    btn.disabled = true;
    btn.textContent = "Обчислення нечіткого виведення...";

    const payload = {
        tz_text: document.getElementById('tz_text').value,
        domain: document.getElementById('domain').value,
        benchmark_name: document.getElementById('benchmark_name').value,
        x1_complexity: parseFloat(document.getElementById('x1').value),
        x2_latency: parseFloat(document.getElementById('x2').value),
        x3_memory: parseFloat(document.getElementById('x3').value),
        x5_robustness: parseFloat(document.getElementById('x5').value),
        x7_generalization: parseFloat(document.getElementById('x7').value),
        x10_multimodal: parseFloat(document.getElementById('x10').value),
    };

    try {
        const response = await fetch('/api/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) throw new Error("Помилка сервера при розрахунку.");
        const data = await response.json();
        updateDashboard(data);
    } catch (error) {
        alert("Не вдалося виконати розрахунок: " + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = "Спроєктувати архітектуру та оцінити";
    }
});

function updateDashboard(data) {
    const score = data.sing_score;
    const scoreEl = document.getElementById('sing-value');
    scoreEl.textContent = (score > 0 ? "+" : "") + score.toFixed(3);

    const percent = ((score + 1) / 2) * 100;
    document.getElementById('scale-pointer').style.left = `${Math.max(2, Math.min(98, percent))}%`;

    const banner = document.getElementById('verdict-banner');
    banner.textContent = data.verdict;
    banner.className = `verdict-banner ${data.status_code}`;

    const audit = data.knowledge_audit;
    const probPercent = Math.round(audit.generative_probability * 100);
    const genProbEl = document.getElementById('gen-prob');
    genProbEl.textContent = `${probPercent}%`;
    genProbEl.style.color = audit.generative_probability > audit.allowed_threshold ? '#ef4444' : '#10b981';
    document.getElementById('audit-warning').textContent = audit.warning.replace('(Лаба №1)', '(Частина 1)');

    const traceList = document.getElementById('reasoning-list');
    traceList.innerHTML = '';
    data.reasoning_trace.forEach(item => {
        const li = document.createElement('li');
        li.textContent = item;
        traceList.appendChild(li);
    });

    const arch = data.architecture_synthesis;
    document.getElementById('arch-title').textContent = arch.recommended_architecture;
    document.getElementById('benchmark-badge').textContent = `Рекомендований еталон: ${arch.suggested_benchmark}`;

    const diagramContainer = document.getElementById('diagram-container');
    diagramContainer.innerHTML = '';

    let specLines = [
        `# АРХІТЕКТУРА: ${arch.recommended_architecture}`,
        `# ЕТАЛОН ПОРІВНЯНЯ: ${arch.suggested_benchmark}`,
        `# ІНДЕКС ЕФЕКТИВНОСТІ (Sing): ${(score > 0 ? "+" : "") + score.toFixed(3)} [${data.verdict}]`,
        `# ------------------------------------------------------------------`,
        `# Шар (Layer)              | Тип блоку                      | Розмірність тензора   | Параметри`,
        `# ------------------------------------------------------------------`
    ];

    arch.blueprint_layers.forEach((layer, idx) => {
        const node = document.createElement('div');
        node.className = 'layer-node';
        node.innerHTML = `
            <div>
                <div class="layer-name">${idx + 1}. ${layer.name}</div>
                <div class="layer-type">${layer.type}</div>
            </div>
            <div class="layer-meta">
                <span class="layer-shape">${layer.shape}</span>
                <span class="layer-params">${layer.params} params</span>
            </div>
        `;
        diagramContainer.appendChild(node);

        if (idx < arch.blueprint_layers.length - 1) {
            const arrow = document.createElement('div');
            arrow.className = 'layer-arrow';
            arrow.textContent = '↓';
            diagramContainer.appendChild(arrow);
        }

        const col1 = `${idx + 1}. ${layer.name}`.padEnd(24);
        const col2 = layer.type.padEnd(30);
        const col3 = layer.shape.padEnd(21);
        specLines.push(`${col1} | ${col2} | ${col3} | ${layer.params}`);
    });

    document.getElementById('blueprint-spec').textContent = specLines.join('\n');
}

// ==================== ЛОГІКА ЧАСТИНИ 2 ====================
const TEMPLATE_DEFAULTS = {
    neural_architecture: {
        name: "EfficientNet-B0",
        family: "Compound_Scaled_CNN",
        flops_score: 35,
        latency_score: 28,
        memory_score: 32,
        multimodal: "no"
    },
    tz_requirement: {
        domain: "Medical_Imaging_2D",
        max_latency: 50,
        min_robustness: 90
    },
    hardware_constraint: {
        platform: "NVIDIA_Jetson_Nano",
        ram_mb: 4096,
        accelerator: "GPU_Maxwell_128"
    }
};

function renderSlotInputs() {
    const tpl = document.getElementById('fact-template').value;
    const container = document.getElementById('dynamic-slots-container');
    const defaults = TEMPLATE_DEFAULTS[tpl];
    container.innerHTML = '';

    Object.entries(defaults).forEach(([slotName, defaultVal]) => {
        const div = document.createElement('div');
        div.className = 'input-group';
        div.style.marginBottom = '4px';
        div.innerHTML = `
            <label>${slotName}:</label>
            <input type="text" class="slot-input" data-slot="${slotName}" value="${defaultVal}">
        `;
        container.appendChild(div);
    });
}

function logClips(msg) {
    const logEl = document.getElementById('clips-log');
    const time = new Date().toLocaleTimeString();
    logEl.innerHTML = `[${time}] ${msg}<br>` + logEl.innerHTML;
}

async function loadFacts() {
    try {
        const res = await fetch('/api/facts');
        const data = await res.json();
        renderFactsList(data.facts);
    } catch (e) {
        logClips("Помилка з'єднання з сервером /api/facts");
    }
}

function prefillModify(numId, firstSlot, firstVal) {
    document.getElementById('mod-id').value = numId;
    document.getElementById('mod-slot').value = firstSlot;
    document.getElementById('mod-val').value = firstVal;
}

function renderFactsList(facts) {
    const listEl = document.getElementById('facts-list');
    document.getElementById('facts-count-badge').textContent = `Активних фактів: ${facts.length}`;
    document.getElementById('stat-arch').textContent = facts.filter(f => f.template === 'neural_architecture').length;
    document.getElementById('stat-tz').textContent = facts.filter(f => f.template === 'tz_requirement').length;
    document.getElementById('stat-hw').textContent = facts.filter(f => f.template === 'hardware_constraint').length;

    listEl.innerHTML = '';

    if (facts.length === 0) {
        listEl.innerHTML = '<p class="placeholder-text" style="grid-column: 1 / -1;">Робоча пам’ять порожня (0 фактів). Натисніть (reset) для завантаження deffacts.</p>';
        return;
    }

    facts.forEach(f => {
        const entries = Object.entries(f.slots);
        const rowsHtml = entries
            .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`)
            .join('');

        const [firstKey, firstVal] = entries[0] || ['', ''];

        const card = document.createElement('div');
        card.className = `fact-card tpl-${f.template}`;
        card.innerHTML = `
            <div class="fact-card-top">
                <span class="fact-id-tag">${f.id} &lt;Fact-${f.num_id}&gt;</span>
                <span class="fact-tpl-tag">${f.template}</span>
            </div>
            <table class="fact-slots-table">
                <tbody>${rowsHtml}</tbody>
            </table>
            <div class="fact-card-actions">
                <button class="mini-btn" onclick="prefillModify(${f.num_id}, '${firstKey}', '${firstVal}')">modify</button>
                <button class="mini-btn del" onclick="retractSingleFact(${f.num_id})">retract ${f.num_id}</button>
            </div>
        `;
        listEl.appendChild(card);
    });
}

async function assertNewFact() {
    const tpl = document.getElementById('fact-template').value;
    const slots = {};
    document.querySelectorAll('.slot-input').forEach(inp => {
        const raw = inp.value.trim();
        slots[inp.dataset.slot] = isNaN(raw) || raw === '' ? raw : Number(raw);
    });

    const res = await fetch('/api/facts/assert', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ template: tpl, slots })
    });
    const data = await res.json();
    logClips(data.message);
    renderFactsList(data.facts);
}

async function modifyExistingFact() {
    const num_id = parseInt(document.getElementById('mod-id').value);
    const slot_name = document.getElementById('mod-slot').value.trim();
    const rawVal = document.getElementById('mod-val').value.trim();
    const new_value = isNaN(rawVal) || rawVal === '' ? rawVal : Number(rawVal);

    const res = await fetch('/api/facts/modify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ num_id, slot_name, new_value })
    });
    const data = await res.json();
    if (!res.ok) {
        logClips(`ПОМИЛКА: ${data.detail}`);
        return;
    }
    logClips(data.message);
    renderFactsList(data.facts);
}

async function retractSingleFact(numId) {
    const res = await fetch('/api/facts/retract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ num_ids: [numId] })
    });
    const data = await res.json();
    logClips(data.message);
    renderFactsList(data.facts);
}

async function retractOddFacts() {
    const resFacts = await fetch('/api/facts');
    const current = await resFacts.json();
    const oddIds = current.facts.filter(f => f.num_id % 2 !== 0).map(f => f.num_id);
    if (oddIds.length === 0) return;

    const res = await fetch('/api/facts/retract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ num_ids: oddIds })
    });
    const data = await res.json();
    logClips(data.message);
    renderFactsList(data.facts);
}

async function resetFacts() {
    const res = await fetch('/api/facts/reset', { method: 'POST' });
    const data = await res.json();
    logClips(data.message);
    renderFactsList(data.facts);
}

async function clearFacts() {
    const res = await fetch('/api/facts/clear', { method: 'POST' });
    const data = await res.json();
    logClips(data.message);
    renderFactsList(data.facts);
}

// ==================== ЛОГІКА ЧАСТИНИ 4 (PYTHON RULE ENGINE & TMS) ====================
async function loadEngineState() {
    try {
        const res = await fetch('/api/engine/state');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        renderEngine(await res.json());
        esfLoadLatencyReport();
    } catch (e) {
        document.getElementById('eng-logs').innerHTML = `<span style="color:#f87171;">Помилка підключення до /api/engine/state (${e.message}). Перезапустіть uvicorn.</span>`;
    }
}

async function engineRun() {
    const res = await fetch('/api/engine/run', { method: 'POST' });
    renderEngine(await res.json());
}

async function engineReset() {
    const res = await fetch('/api/engine/reset', { method: 'POST' });
    renderEngine(await res.json());
    esfLoadLatencyReport();
}

async function engineToggleRule(ruleId) {
    const res = await fetch(`/api/engine/rules/${ruleId}/toggle`, { method: 'POST' });
    renderEngine(await res.json());
}

async function engineUpdateSLA() {
    const payload = {
        max_latency_ms: parseInt(document.getElementById('eng-sla-lat').value, 10),
        max_ram_mb: parseInt(document.getElementById('eng-sla-ram').value, 10),
        min_accuracy: parseFloat(document.getElementById('eng-sla-acc').value),
    };
    const res = await fetch('/api/engine/sla', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    renderEngine(await res.json());
}

async function engineAddArch() {
    const payload = {
        name: document.getElementById('eng-arch-name').value.trim() || 'CustomNet',
        latency_ms: parseInt(document.getElementById('eng-arch-lat').value, 10),
        ram_mb: parseInt(document.getElementById('eng-arch-ram').value, 10),
        accuracy: parseFloat(document.getElementById('eng-arch-acc').value),
        int8: true,
    };
    const res = await fetch('/api/engine/architecture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    renderEngine(await res.json());
    esfLoadLatencyReport();
}

async function engineRetractFact(factId) {
    const res = await fetch(`/api/engine/facts/${factId}`, { method: 'DELETE' });
    renderEngine(await res.json());
    esfLoadLatencyReport();
}

function renderEngine(state) {
    // 1. База продукційних правил
    const rulesContainer = document.getElementById('eng-rules-list');
    rulesContainer.innerHTML = state.rules.map(r => {
        const firedCount = r.activations.length;
        const firedBadge = firedCount > 0
            ? `<span class="fired-badge active">Спрацювало: ${firedCount}</span>`
            : `<span class="fired-badge">Очікує</span>`;

        const activationsHtml = firedCount > 0
            ? `<ul class="rule-activations">${r.activations.map(a => `<li>✓ ${a}</li>`).join('')}</ul>`
            : '';

        return `
            <div class="rule-card ${r.enabled ? '' : 'disabled'}">
                <div class="rule-card-header">
                    <div class="rule-name-group">
                        <span class="rule-name">${r.name}</span>
                        <span class="ce-badge">${r.ce_badge}</span>
                    </div>
                    <div class="rule-controls">
                        ${firedBadge}
                        <button class="mini-btn" onclick="engineToggleRule('${r.id}')">${r.enabled ? 'Вимкнути' : 'Увімкнути'}</button>
                    </div>
                </div>
                <p class="rule-desc">${r.description}</p>
                <code class="rule-code">${r.python_expr}</code>
                ${activationsHtml}
            </div>
        `;
    }).join('');

    // 2. Робоча пам'ять фактів
    document.getElementById('eng-facts-badge').textContent = `Активних фактів: ${state.facts.length}`;
    const factsGrid = document.getElementById('eng-facts-grid');
    factsGrid.innerHTML = state.facts.map(f => {
        const isLogical = f.support === 'logical';
        const supportTag = isLogical
            ? `<span class="fact-tpl-tag tms">logical · TMS [${f.premises.map(p => 'f-' + p).join(', ')}]</span>`
            : `<span class="fact-tpl-tag">default · ${f.kind}</span>`;

        const rowsHtml = Object.entries(f.data)
            .map(([k, v]) => `<tr><td>${k}</td><td>${Array.isArray(v) ? v.join(', ') : v}</td></tr>`)
            .join('');

        return `
            <div class="fact-card tpl-${f.kind} ${isLogical ? 'logical-fact' : ''}">
                <div class="fact-card-top">
                    <span class="fact-id-tag">f-${f.id} &lt;Fact-${f.id}&gt;</span>
                    ${supportTag}
                </div>
                <table class="fact-slots-table">
                    <tbody>${rowsHtml}</tbody>
                </table>
                <div class="fact-card-actions">
                    <button class="mini-btn del" onclick="engineRetractFact(${f.id})">retract ${f.id}</button>
                </div>
            </div>
        `;
    }).join('');

    // 3. Журнал TMS
    const logsEl = document.getElementById('eng-logs');
    logsEl.innerHTML = state.logs.map(entry => {
        const color = entry.level === 'tms' ? '#34d399'
            : entry.level === 'rule' ? '#38bdf8'
            : entry.level === 'warn' ? '#f87171'
            : '#94a3b8';
        return `<div style="color:${color};">&gt; ${entry.message}</div>`;
    }).join('');
    logsEl.scrollTop = logsEl.scrollHeight;
}

renderSlotInputs();
loadFacts();

async function esgLoadState() {
    const res = await fetch('/api/es-globals');
    if (!res.ok) return;
    const data = await res.json();
    esgRender(data);
}

async function esgSetGlobal(name, value) {
    const res = await fetch('/api/es-globals/set', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, value })
    });
    const data = await res.json();
    if (!res.ok) {
        document.getElementById('esg-output').textContent = `Помилка: ${data.detail || res.status}`;
        return;
    }
    await esgLoadState();
}

async function esgResolve() {
    const res = await fetch('/api/es-globals/resolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
    });
    const data = await res.json();
    if (!res.ok) {
        document.getElementById('esg-output').textContent = `Помилка: ${data.detail || res.status}`;
        return;
    }
    esgRender(data);
}

async function esgReset(includeStateMemory) {
    const res = await fetch(`/api/es-globals/reset?include_state_memory=${includeStateMemory}`, {
        method: 'POST'
    });
    if (!res.ok) return;
    const data = await res.json();
    esgRender(data);
}

function esgRender(data) {
    const g = data.globals || {};
    document.getElementById('esg-strategy').value = g['?*conflict_strategy*'] || 'lex';
    document.getElementById('esg-direction').value = g['?*inference_direction*'] || 'forward';
    document.getElementById('esg-explanation-mode').value = g['?*explanation_mode*'] || 'user';

    const cf = Number(g['?*cf_threshold*'] ?? 0.6);
    document.getElementById('esg-cf').value = cf;
    document.getElementById('esg-cf-label').textContent = cf.toFixed(2);

    document.getElementById('esg-counters').textContent =
        `Циклів (?*inference_cycle_count*): ${g['?*inference_cycle_count*'] ?? 0} | ` +
        `Вирішено конфліктів (?*total_conflicts_resolved*): ${g['?*total_conflicts_resolved*'] ?? 0} | ` +
        `Остання стратегія: ${g['?*last_strategy_used*'] || '-'}`;

    const out = document.getElementById('esg-output');
    const memory = data.state_memory || [];
    if (!memory.length) {
        out.textContent = 'Пам’ять станів порожня. Натисніть «Вирішити конфліктну множину».';
        return;
    }
    out.textContent = memory
        .slice()
        .reverse()
        .map(m => `[Цикл ${m.cycle} | ${m.timestamp}] ${m.explanation}`)
        .join('\n');
}

// ==================== МІСТ ЛР № 6 <-> KRATOS_ENGINE ====================
async function esfLoadLatencyReport() {
    const out = document.getElementById('esf-bridge-output');
    if (!out) return false;

    const btn = document.getElementById('esf-bridge-btn');
    if (btn) {
        if (!btn.dataset.origText) btn.dataset.origText = btn.textContent;
        btn.disabled = true;
        btn.textContent = 'Оновлення...';
    }

    try {
        const res = await fetch('/api/engine/latency-report', { cache: 'no-store' });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            out.textContent = `Помилка HTTP ${res.status}: ${data.detail || 'не вдалося отримати звіт'}`;
            return false;
        }
        if (!data.ok) {
            out.textContent = data.error || 'Недостатньо даних у KRATOS_ENGINE.';
            return false;
        }

        const fmtVal = (v) => {
            if (v === null || v === undefined) return 'недоступно (функцію видалено або метод не спрацював)';
            return typeof v === 'object' ? JSON.stringify(v, null, 2) : String(v);
        };

        const time = new Date().toLocaleTimeString('uk-UA');
        const lines = [
            `[Оновлено: ${time}]`,
            `Архітектури (${data.architectures.length}): ${data.architectures.join(', ')}`,
            `Затримки (мс): [${data.latencies_ms.join(', ')}]`,
            `avg_latency_flex (перші до 3): ${fmtVal(data.avg_first_up_to_3_ms)}`,
            `latency_spread (усі моделі): ${fmtVal(data.spread_all_ms)}`,
            `show_latency_range("KRATOS_Cluster", min, max):\n${fmtVal(data.range_dispatch)}`
        ];

        if (Array.isArray(data.errors) && data.errors.length > 0) {
            lines.push(`Помилки викликів:\n- ${data.errors.join('\n- ')}`);
        }

        out.textContent = lines.join('\n');
        return true;
    } catch (e) {
        out.textContent = `Помилка підключення до /api/engine/latency-report: ${e.message}`;
        return false;
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.textContent = btn.dataset.origText;
        }
    }
}

// ==================== ФУНКЦІЇ ТА РОДОВІ МЕТОДИ (ЛР № 6) ====================
const esfState = {
    deffunctions: [],
    generics: [],
    library: [],
    libTimer: null,
};

function esfEsc(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function esfFormatArgs(args) {
    return Array.isArray(args) ? args.map(a => JSON.stringify(a)).join(', ') : '';
}

function esfParseArgs(raw) {
    const trimmed = raw.trim();
    if (!trimmed) return [];
    const parsed = JSON.parse(`[${trimmed}]`);
    if (!Array.isArray(parsed)) {
        throw new Error('Очікується список аргументів у JSON-стилі через кому.');
    }
    return parsed;
}

function esfRefreshBridge() {
    if (typeof esfLoadLatencyReport === 'function') {
        esfLoadLatencyReport();
    }
}

function esfSetOutputHtml(html) {
    const out = document.getElementById('esf-output');
    if (out) out.innerHTML = html;
}

function esfSetOutputText(text, color = '#38bdf8') {
    esfSetOutputHtml(`<span style="color:${color};">${esfEsc(text)}</span>`);
}

function esfRenderCallResult(data) {
    if (!data.ok) {
        const lines = [`<span style="color:#f87171;">ПОМИЛКА: ${esfEsc(data.error || 'невідома помилка')}</span>`];
        if (Array.isArray(data.trace) && data.trace.length > 0) {
            lines.push('<span style="color:#94a3b8;">Трасування перевірки методів:</span>');
            data.trace.forEach(t => {
                lines.push(
                    `<span style="color:#94a3b8;">  ✗ #${esfEsc(t.index)} ${esfEsc(t.signature)} — ${esfEsc(t.reason)}</span>`
                );
            });
        }
        esfSetOutputHtml(lines.join('\n'));
        return;
    }

    const argsText = esfFormatArgs(data.args);
    const resultText = typeof data.result === 'string'
        ? JSON.stringify(data.result)
        : JSON.stringify(data.result);

    const lines = [
        `<span style="color:#38bdf8;">[${esfEsc(data.kind)}] ${esfEsc(data.name)}(${esfEsc(argsText)})</span>`,
        `<span style="color:#34d399;font-weight:600;">Результат: ${esfEsc(resultText)}</span>`,
    ];

    if (data.kind === 'generic') {
        lines.push(
            `<span style="color:#facc15;">Спрацював метод #${esfEsc(data.matched_index)}: ${esfEsc(data.matched_signature)}</span>`
        );
        if (Array.isArray(data.trace) && data.trace.length > 0) {
            lines.push('<span style="color:#94a3b8;">Трасування вибору методу:</span>');
            data.trace.forEach(t => {
                if (t.matched) {
                    lines.push(
                        `<span style="color:#34d399;font-weight:600;">  ✓ #${esfEsc(t.index)} ${esfEsc(t.signature)} — ${esfEsc(t.reason)}</span>`
                    );
                } else {
                    lines.push(
                        `<span style="color:#94a3b8;opacity:0.8;">  ✗ #${esfEsc(t.index)} ${esfEsc(t.signature)} — ${esfEsc(t.reason)}</span>`
                    );
                }
            });
        }
    }

    esfSetOutputHtml(lines.join('\n'));
}

async function esfLoadAll() {
    try {
        const res = await fetch('/api/es-functions', { cache: 'no-store' });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка завантаження /api/es-functions: ${data.error || res.status}`, '#f87171');
            return false;
        }
        esfState.deffunctions = data.deffunctions || [];
        esfState.generics = data.generics || [];
        esfState.library = data.library || [];
        esfRenderDeffunctions();
        esfRenderGenerics();
        esfRenderLibrary(esfState.library);
        return true;
    } catch (e) {
        esfSetOutputText(`Помилка підключення до /api/es-functions: ${e.message}`, '#f87171');
        return false;
    }
}

function esfRenderDeffunctions() {
    const tbody = document.getElementById('esf-deffn-tbody');
    if (!tbody) return;

    if (!esfState.deffunctions.length) {
        tbody.innerHTML = '<tr><td colspan="4" style="padding:8px;color:#94a3b8;">Немає зареєстрованих deffunction.</td></tr>';
        return;
    }

    tbody.innerHTML = esfState.deffunctions.map((fn, idx) => `
        <tr style="border-bottom:1px solid rgba(51,65,85,0.55);">
            <td style="padding:6px 8px;vertical-align:top;">
                <code style="color:#facc15;">${esfEsc(fn.name)}</code>
                ${fn.is_builtin ? '' : '<div style="font-size:0.7rem;color:#94a3b8;">custom</div>'}
            </td>
            <td style="padding:6px 8px;vertical-align:top;">
                <code style="color:#a7f3d0;">${esfEsc(fn.signature)}</code>
                <div style="font-size:0.72rem;color:#94a3b8;margin-top:2px;">${esfEsc(fn.clips_signature)}</div>
            </td>
            <td style="padding:6px 8px;vertical-align:top;color:#cbd5e1;">${esfEsc(fn.description)}</td>
            <td style="padding:6px 8px;vertical-align:top;white-space:nowrap;">
                <button type="button" class="mini-btn" data-esf-act="test-fn" data-idx="${idx}">Тест</button>
                <button type="button" class="mini-btn" data-esf-act="pp-fn" data-name="${esfEsc(fn.name)}">pp</button>
                <button type="button" class="mini-btn del" data-esf-act="del-fn" data-name="${esfEsc(fn.name)}">Видалити</button>
            </td>
        </tr>
    `).join('');
}

function esfRenderGenerics() {
    const container = document.getElementById('esf-generic-list');
    if (!container) return;

    if (!esfState.generics.length) {
        container.innerHTML = '<p style="color:#94a3b8;font-size:0.84rem;padding:6px 0;">Родові функції відсутні. Додайте метод нижче або натисніть «Скинути до стартових».</p>';
        return;
    }

    container.innerHTML = esfState.generics.map(gf => {
        const methodRows = gf.methods.length
            ? gf.methods.map(m => `
                <tr style="border-bottom:1px solid rgba(51,65,85,0.55);">
                    <td style="padding:5px 8px;color:#facc15;font-weight:700;">#${esfEsc(m.index)}</td>
                    <td style="padding:5px 8px;"><code style="color:#a7f3d0;">${esfEsc(m.signature)}</code></td>
                    <td style="padding:5px 8px;color:#cbd5e1;">${esfEsc(m.description || m.body_expr || '—')}</td>
                    <td style="padding:5px 8px;white-space:nowrap;">
                        <button type="button" class="mini-btn del" data-esf-act="del-method" data-generic="${esfEsc(gf.name)}" data-index="${esfEsc(m.index)}">undefmethod #${esfEsc(m.index)}</button>
                    </td>
                </tr>
            `).join('')
            : '<tr><td colspan="4" style="padding:6px 8px;color:#94a3b8;">Методiв ще немає.</td></tr>';

        return `
            <div style="background:rgba(15,23,42,0.75);border:1px solid #334155;border-left:3px solid #3b82f6;border-radius:8px;padding:10px;margin-bottom:10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
                    <div>
                        <code style="color:#facc15;font-weight:700;font-size:0.9rem;">${esfEsc(gf.name)}</code>
                        <span style="color:#94a3b8;font-size:0.8rem;margin-left:8px;">(${esfEsc(gf.method_count)} методів)${gf.description ? ' — ' + esfEsc(gf.description) : ''}</span>
                    </div>
                    <div style="display:flex;gap:6px;">
                        <button type="button" class="mini-btn" data-esf-act="pp-generic" data-name="${esfEsc(gf.name)}">pp</button>
                        <button type="button" class="mini-btn del" data-esf-act="del-generic" data-name="${esfEsc(gf.name)}">undefgeneric</button>
                    </div>
                </div>
                <div style="overflow-x:auto;">
                    <table style="width:100%;border-collapse:collapse;font-size:0.81rem;">
                        <thead>
                            <tr style="border-bottom:1px solid #334155;color:#94a3b8;text-align:left;">
                                <th style="padding:4px 8px;">Індекс</th>
                                <th style="padding:4px 8px;">Сигнатура</th>
                                <th style="padding:4px 8px;">Опис / тіло</th>
                                <th style="padding:4px 8px;">Дія</th>
                            </tr>
                        </thead>
                        <tbody>${methodRows}</tbody>
                    </table>
                </div>
            </div>
        `;
    }).join('');
}

function esfRenderLibrary(items) {
    const tbody = document.getElementById('esf-lib-tbody');
    if (!tbody) return;
    esfState.library = items;

    if (!items.length) {
        tbody.innerHTML = '<tr><td colspan="5" style="padding:8px;color:#94a3b8;">Нічого не знайдено.</td></tr>';
        return;
    }

    tbody.innerHTML = items.map((item, idx) => `
        <tr style="border-bottom:1px solid rgba(51,65,85,0.55);">
            <td style="padding:5px 8px;"><code style="color:#facc15;">${esfEsc(item.clips_name)}</code></td>
            <td style="padding:5px 8px;color:#94a3b8;">${esfEsc(item.category)}</td>
            <td style="padding:5px 8px;"><code style="color:#a7f3d0;">${esfEsc(item.signature)}</code></td>
            <td style="padding:5px 8px;color:#cbd5e1;">${esfEsc(item.description)}</td>
            <td style="padding:5px 8px;white-space:nowrap;">
                <button type="button" class="mini-btn" data-esf-act="test-lib" data-idx="${idx}">Тест</button>
            </td>
        </tr>
    `).join('');
}

function esfFillCallForm(kind, name, args) {
    const kindEl = document.getElementById('esf-call-kind');
    const nameEl = document.getElementById('esf-call-name');
    const argsEl = document.getElementById('esf-call-args');
    if (kindEl) kindEl.value = kind;
    if (nameEl) nameEl.value = name;
    if (argsEl) argsEl.value = esfFormatArgs(args);
}

async function esfCall(kind, name, args) {
    esfFillCallForm(kind, name, args);
    try {
        const res = await fetch('/api/es-functions/call', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ kind, name, args }),
        });
        const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
        esfRenderCallResult(data);
    } catch (e) {
        esfSetOutputText(`Помилка виклику /api/es-functions/call: ${e.message}`, '#f87171');
    }
}

async function esfPrettyPrint(kind, name) {
    const ppBox = document.getElementById('esf-pp-box');
    try {
        const res = await fetch(`/api/es-functions/pp/${encodeURIComponent(kind)}/${encodeURIComponent(name)}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка pp: ${data.error || res.status}`, '#f87171');
            return;
        }
        const parts = [];
        if (data.python_source) parts.push(`# Python (ppdeffunction)\n${data.python_source}`);
        if (data.clips_source) parts.push(`; CLIPS-аналог\n${data.clips_source}`);
        if (ppBox) {
            ppBox.textContent = parts.join('\n\n');
            ppBox.hidden = false;
            ppBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    } catch (e) {
        esfSetOutputText(`Помилка pp: ${e.message}`, '#f87171');
    }
}

async function esfAddDeffunction() {
    const name = document.getElementById('esf-newfn-name').value.trim();
    const paramsRaw = document.getElementById('esf-newfn-params').value;
    const restRaw = document.getElementById('esf-newfn-rest').value.trim();
    const expr = document.getElementById('esf-newfn-expr').value.trim();

    if (!name || !expr) {
        esfSetOutputText('Вкажіть назву функції та Python-вираз.', '#f87171');
        return;
    }

    const params = paramsRaw.split(',').map(s => s.trim()).filter(Boolean);
    try {
        const res = await fetch('/api/es-functions/deffunction', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name,
                params,
                rest_param: restRaw || null,
                expr,
            }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка створення deffunction: ${data.error || res.status}`, '#f87171');
            return;
        }
        esfSetOutputText(`Збережено deffunction: ${data.deffunction.signature}`, '#34d399');
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

async function esfDeleteDeffunction(name) {
    try {
        const res = await fetch(`/api/es-functions/deffunction/${encodeURIComponent(name)}`, {
            method: 'DELETE',
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка видалення: ${data.error || res.status}`, '#f87171');
            return;
        }
        const ppBox = document.getElementById('esf-pp-box');
        if (ppBox) ppBox.hidden = true;
        esfSetOutputText(`Видалено deffunction '${data.deleted}'.`, '#34d399');
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

async function esfAddMethod() {
    const generic_name = document.getElementById('esf-m-generic').value.trim();
    const indexRaw = document.getElementById('esf-m-index').value.trim();
    const replace = document.getElementById('esf-m-replace').checked;
    const param_names = document.getElementById('esf-m-names').value.split(',').map(s => s.trim()).filter(Boolean);
    const param_types = document.getElementById('esf-m-types').value.split(',').map(s => s.trim()).filter(Boolean);
    const queryRaw = document.getElementById('esf-m-query').value.trim();
    const body_expr = document.getElementById('esf-m-body').value.trim();

    if (!generic_name || !body_expr) {
        esfSetOutputText('Вкажіть назву родової функції та тіло методу.', '#f87171');
        return;
    }
    if (param_names.length !== param_types.length) {
        esfSetOutputText('Кількість імен і типів параметрів має збігатися.', '#f87171');
        return;
    }

    try {
        const res = await fetch('/api/es-functions/method', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                generic_name,
                index: indexRaw ? parseInt(indexRaw, 10) : null,
                replace,
                param_names,
                param_types,
                query_expr: queryRaw || null,
                body_expr,
            }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка defmethod: ${data.error || res.status}`, '#f87171');
            return;
        }
        esfSetOutputText(`Додано метод #${data.added_index} у '${generic_name}' (replace=${replace}).`, '#34d399');
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

async function esfDeleteMethod(genericName, index) {
    try {
        const res = await fetch(
            `/api/es-functions/generic/${encodeURIComponent(genericName)}/method/${encodeURIComponent(index)}`,
            { method: 'DELETE' }
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка undefmethod: ${data.error || res.status}`, '#f87171');
            return;
        }
        esfSetOutputText(`Видалено метод #${data.removed_index} із '${genericName}'.`, '#34d399');
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

async function esfDeleteGeneric(genericName) {
    try {
        const res = await fetch(`/api/es-functions/generic/${encodeURIComponent(genericName)}`, {
            method: 'DELETE',
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка undefgeneric: ${data.error || res.status}`, '#f87171');
            return;
        }
        const ppBox = document.getElementById('esf-pp-box');
        if (ppBox) ppBox.hidden = true;
        esfSetOutputText(
            `Видалено '${data.deleted_generic}' разом із ${data.removed_methods} методом(ами).`,
            '#34d399'
        );
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

async function esfSearchLibrary() {
    const q = document.getElementById('esf-lib-q').value.trim();
    const category = document.getElementById('esf-lib-cat').value;
    const params = new URLSearchParams();
    if (q) params.set('q', q);
    if (category) params.set('category', category);

    try {
        const res = await fetch(`/api/es-functions/library?${params.toString()}`);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) return;
        esfRenderLibrary(data.items || []);
    } catch (e) {
        esfSetOutputText(`Помилка пошуку в бібліотеці: ${e.message}`, '#f87171');
    }
}

async function esfReset() {
    try {
        const res = await fetch('/api/es-functions/reset', { method: 'POST' });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            esfSetOutputText(`Помилка скидання: ${data.error || res.status}`, '#f87171');
            return;
        }
        const ppBox = document.getElementById('esf-pp-box');
        if (ppBox) ppBox.hidden = true;
        esfSetOutputText(data.message || 'Стартові функції відновлено.', '#34d399');
        await esfLoadAll();
        esfRefreshBridge();
    } catch (e) {
        esfSetOutputText(`Помилка мережі: ${e.message}`, '#f87171');
    }
}

function esfInit() {
    const panel = document.getElementById('esf-panel');
    if (!panel) return;

    const refreshBtn = document.getElementById('esf-refresh-btn');
    refreshBtn?.addEventListener('click', async () => {
        if (!refreshBtn.dataset.origText) refreshBtn.dataset.origText = refreshBtn.textContent;
        refreshBtn.disabled = true;
        refreshBtn.textContent = 'Оновлення...';
        try {
            const [okAll, okBridge] = await Promise.all([
                esfLoadAll(),
                typeof esfLoadLatencyReport === 'function' ? esfLoadLatencyReport() : Promise.resolve(true),
            ]);
            if (okAll && okBridge) {
                const time = new Date().toLocaleTimeString('uk-UA');
                esfSetOutputText(
                    `Оновлено (${time}): deffunction — ${esfState.deffunctions.length}, defgeneric — ${esfState.generics.length}, бібліотека — ${esfState.library.length}.`,
                    '#34d399'
                );
            } else if (okAll && !okBridge) {
                esfSetOutputText('Функції оновлено, але не вдалося оновити звіт KRATOS_ENGINE.', '#facc15');
            }
        } finally {
            refreshBtn.disabled = false;
            refreshBtn.textContent = refreshBtn.dataset.origText;
        }
    });

    const bridgeBtn = document.getElementById('esf-bridge-btn');
    if (bridgeBtn && !bridgeBtn.hasAttribute('onclick')) {
        bridgeBtn.addEventListener('click', () => esfLoadLatencyReport());
    }

    document.getElementById('esf-reset-btn')?.addEventListener('click', esfReset);

    // Швидкі кнопки викликів
    panel.querySelectorAll('button[data-kind][data-name][data-args]').forEach(btn => {
        btn.addEventListener('click', () => {
            try {
                const args = JSON.parse(btn.dataset.args);
                esfCall(btn.dataset.kind, btn.dataset.name, args);
            } catch (e) {
                esfSetOutputText(`Некоректні data-args: ${e.message}`, '#f87171');
            }
        });
    });

    // Ручний виклик
    document.getElementById('esf-call-btn')?.addEventListener('click', () => {
        const kind = document.getElementById('esf-call-kind').value;
        const name = document.getElementById('esf-call-name').value.trim();
        const rawArgs = document.getElementById('esf-call-args').value;
        if (!name) {
            esfSetOutputText('Вкажіть назву функції.', '#f87171');
            return;
        }
        try {
            const args = esfParseArgs(rawArgs);
            esfCall(kind, name, args);
        } catch (e) {
            esfSetOutputText(`Помилка розбору аргументів (пишіть через кому без зовнішніх []): ${e.message}`, '#f87171');
        }
    });

    // Створення deffunction та defmethod
    document.getElementById('esf-newfn-btn')?.addEventListener('click', esfAddDeffunction);
    document.getElementById('esf-m-btn')?.addEventListener('click', esfAddMethod);

    // Пошук у бібліотеці з debounce
    document.getElementById('esf-lib-q')?.addEventListener('input', () => {
        clearTimeout(esfState.libTimer);
        esfState.libTimer = setTimeout(esfSearchLibrary, 180);
    });
    document.getElementById('esf-lib-cat')?.addEventListener('change', esfSearchLibrary);

    // Делегована обробка кнопок у таблицях (працює з назвами на кшталт str-cat, nth$)
    panel.addEventListener('click', ev => {
        const btn = ev.target.closest('button[data-esf-act]');
        if (!btn) return;
        const act = btn.dataset.esfAct;
        if (act === 'test-fn') {
            const fn = esfState.deffunctions[Number(btn.dataset.idx)];
            if (fn) esfCall('deffunction', fn.name, fn.example_args || []);
        } else if (act === 'pp-fn') {
            esfPrettyPrint('deffunction', btn.dataset.name);
        } else if (act === 'del-fn') {
            esfDeleteDeffunction(btn.dataset.name);
        } else if (act === 'pp-generic') {
            esfPrettyPrint('generic', btn.dataset.name);
        } else if (act === 'del-generic') {
            esfDeleteGeneric(btn.dataset.name);
        } else if (act === 'del-method') {
            esfDeleteMethod(btn.dataset.generic, Number(btn.dataset.index));
        } else if (act === 'test-lib') {
            const item = esfState.library[Number(btn.dataset.idx)];
            if (item) esfCall('library', item.clips_name, item.example_args || []);
        }
    });

    esfLoadAll();
}

document.addEventListener('DOMContentLoaded', () => {
    esgLoadState();
    esfInit();
    esfRefreshBridge();
});

// === Частина 7–8: ООП (COOL / Python) ===
function renderOOP(data) {
  const fields = [
    ["Клас", data.class],
    ["safety", data.safety],
    ["hammer", data.hammer],
    ["chamber", data.chamber],
    ["rounds", data.rounds],
    ["slide", data.slide],
    ["magazine", data.magazine],
    ["task.check", data.check],
    ["task.fired", data.fired],
  ];
  const slotsEl = document.getElementById("oop-slots");
  if (slotsEl) {
    slotsEl.innerHTML = fields.map(
      ([k, v]) => `
        <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:10px 12px;">
          <div style="font-size:12px; color:#94a3b8;">${k}</div>
          <div style="font-family:Consolas,monospace; font-size:15px; color:#38bdf8; margin-top:2px;">${v}</div>
        </div>`
    ).join("");
  }
  const logEl = document.getElementById("oop-log");
  if (logEl) {
    logEl.textContent = (data.log || []).join("\n");
    logEl.scrollTop = logEl.scrollHeight;
  }
}

async function oopReset() {
  const weapon = document.getElementById("oop-weapon")?.value || "pistol";
  const res = await fetch("/api/oop/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ weapon }),
  });
  renderOOP(await res.json());
}

async function oopStep() {
  const res = await fetch("/api/oop/step", { method: "POST" });
  renderOOP(await res.json());
}

async function oopRun() {
  const res = await fetch("/api/oop/run", { method: "POST" });
  renderOOP(await res.json());
}

// Автоматична ініціалізація при завантаженні сторінки
document.addEventListener("DOMContentLoaded", () => {
  if (document.getElementById("oop-slots")) {
    oopReset();
  }
});