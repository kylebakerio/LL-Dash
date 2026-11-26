// The launcher's Projection switch (2026-11-21, Kyle: "Make sure our launcher allows selecting this projection mode for
// Avalon, strata, etc."). This file decides what the switch's row shows for one preview answer: the `projection` field of
// /api/preview-command or /api/strata/preview (lib/projection.js). It is pure: script.js renders it, and
// test/projection.test.js tests it. Plain script; it sets globalThis.LaunchProjection and also loads under node.
//
// Unlike the Images switch, this one is a SETTING: it is saved with a profile and restored on load (a `bench · ` profile's
// queue preset then has it too), and it stays as it is across an engine switch -- the answer then says whether the new
// launch can take it. Off by default.
//   hidden      no answer (no base config picked, an older server)
//   greyed out  this engine / build / model cannot take it: the reason is shown. While it is on there, it stays
//               clickable so it can be turned off, and the launch is refused with that reason (the server never drops
//               it silently: a run without it would be a stock run)
//   on in base  the Strata base config sets it itself (a ...-esp.json): ticked and greyed out, nothing to add
(function (root) {
    'use strict';
    const base = (p) => String(p || '').split('/').pop();
    const scaleText = (s) => (s == null || !Number.isFinite(Number(s)) ? '?' : (Number.isInteger(Number(s)) ? Number(s).toFixed(1) : String(s)));
    const HIDDEN = { visible: false, enabled: false, checked: false, status: '', tone: 'muted', detail: '', title: '', rowLine: '' };

    /** The vector, its scale and its layers, in a few words. (`span`: where an engine projects instead of a layer range --
     *  Maya's refusal ablation, "every main layer".) */
    function settingsText(info) {
        if (!info) return '';
        const where = info.span ? info.span : `layers ${info.first ?? '?'}..${info.last ?? '?'}`;
        return `${base(info.vector) || 'no vector'} · scale ${scaleText(info.scale)} · ${where}`;
    }

    /**
     * info:   the answer's `projection` (null: none). wanted: whether the switch is asked for (the form's own state).
     * -> { visible, enabled, checked, status, tone: 'ok' | 'warn' | 'muted', detail, title, rowLine }
     */
    function rowState(info, { wanted = false } = {}) {
        if (!info) return { ...HIDDEN };
        const title = [info.cost || '', info.build && info.build.binary ? `build: ${info.build.binary}` : '', info.vector ? `vector: ${info.vector}` : ''].filter(Boolean).join('\n');
        const rowLine = info.row ? `A run with it is its own row ("${info.row}"), never pooled with the stock runs.` : '';
        if (info.baseOn) {
            const plain = info.engine === 'maya' ? 'pick a config whose ablation default is off for a plain launch' : 'pick a config without -esp for a stock launch';
            return { visible: true, enabled: false, checked: true, status: 'on in the base config', tone: 'ok',
                detail: `${settingsText(info)} · this config's own file sets it; ${plain}`, title, rowLine };
        }
        if (!info.supported || !info.available) {
            // on where it cannot be: keep it clickable so it can be turned off; the launch is refused meanwhile
            return { visible: true, enabled: !!wanted, checked: !!wanted, status: wanted ? 'on: this launch is refused' : 'unavailable', tone: 'warn',
                detail: info.reason || 'not available for this launch', title, rowLine: '' };
        }
        const note = info.note ? ` · ${info.note}` : '';
        return { visible: true, enabled: true, checked: !!wanted, status: wanted ? 'on' : 'off', tone: wanted ? 'ok' : 'muted',
            detail: `${settingsText(info)}${note}`, title, rowLine };
    }

    /** Did this launch config ask for the projection? (true / 'on' / 1 / 'true' / 'yes', as lib/projection.js wanted.) */
    function wantsProjection(config) {
        const v = config && config.projection;
        if (v === true || v === 1) return true;
        return ['on', '1', 'true', 'yes'].includes(String(v ?? '').trim().toLowerCase());
    }

    const api = { rowState, wantsProjection, settingsText };
    root.LaunchProjection = api;
    if (typeof module === 'object' && module && module.exports) module.exports = api;
})(globalThis);
