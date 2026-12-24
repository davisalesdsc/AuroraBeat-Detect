-- @description AuroraBeat - BPM fixo: deixa a música selecionada num BPM único (stretch markers) e põe as seções no projeto
-- @version 2.4
-- @about
--   Selecione UM item de áudio e rode a ação. O AuroraBeat (aberto ao menos uma vez no computador)
--   mede as batidas com a rede neural, o projeto passa a ter o BPM fixo escolhido e o áudio é
--   ajustado batida a batida com stretch markers (um item só, sem cortes).
--   Para desfazer: Ctrl+Z, ou rode a ação de novo no mesmo item e escolha "Desfazer".

local r = reaper
local floor, max, min, abs = math.floor, math.max, math.min, math.abs
local script_dir = debug.getinfo(1, "S").source:match("^@(.*[/\\])") or ""
local EXT = "AuroraBeat"
local VERSAO = "2.4"
local M = {}   -- funções puras (testáveis fora do REAPER)

---------------------------------------------------------------------------
-- Cálculo: de onde cada batida está para onde ela vai no BPM fixo
---------------------------------------------------------------------------
-- marks = { {t=, n=}, ... } (t em segundos desde o início do item, n = número da batida)
-- retorna { knots = { {src=, pos=}, ... }, shift, newpos_down, item_pos, tempo_len }
function M.plan(marks, down_t, down_n, bpm, bpb, item_pos, item_len, noquant)
  local beat = 60 / bpm
  local K, shift = {}, 0
  for i, m in ipairs(marks) do K[i] = { src = m.t, pos = noquant and m.t or (down_t + (m.n - down_n) * beat) } end
  -- o trecho antes da 1ª batida toca em velocidade normal: se a grade a puxou para antes
  -- do ponto de partida, empurra tudo para não cortar o começo
  if K[1].pos < K[1].src - 0.001 then
    shift = K[1].src - K[1].pos
    for _, k in ipairs(K) do k.pos = k.pos + shift end
  end
  local anchor = K[1].pos > K[1].src + 0.001   -- início esticado: prende o 0 do áudio no 0 do item
  local pd = down_t + shift
  -- o "1" cai no começo de um compasso do projeto (tempo único: compasso = bpb * beat)
  local barlen = bpb * beat
  local k = floor((item_pos + pd) / barlen + 0.5)
  local new_pos = k * barlen - pd
  while new_pos < -1e-9 do k = k + 1; new_pos = k * barlen - pd end
  if new_pos < 0 then new_pos = 0 end
  local last = K[#K]
  local new_len = last.pos + (item_len - last.src)
  return { knots = K, anchor = anchor, newpos_down = pd, item_pos = new_pos, item_len = new_len, shift = shift }
end

-- arredondamento do app: sobe se a fração > 0.75, senão desce
function M.rbpm(v)
  local f = floor(v)
  return (v - f > 0.75) and f + 1 or f
end

-- Modo "seguir andamentos": cada trecho vai para a grade do seu próprio BPM (inteiro) e o
-- projeto ganha um marcador de tempo em cada mudança.
-- segs = { {t=, bpm=}, ... } (início de cada trecho no áudio)
function M.plan_var(marks, down_t, down_n, segs, bpb, item_pos, item_len, noquant)
  local function bpm_at(t)
    local b = segs[1].bpm
    for _, sg in ipairs(segs) do if sg.t <= t then b = sg.bpm else break end end
    return M.rbpm(b)
  end
  local K = {}
  local b1 = bpm_at(marks[1].t)
  K[1] = { src = marks[1].t, pos = down_t + (marks[1].n - down_n) * 60 / b1 }
  for i = 2, #marks do
    local mid = (marks[i - 1].t + marks[i].t) / 2
    K[i] = { src = marks[i].t, pos = K[i - 1].pos + (marks[i].n - marks[i - 1].n) * 60 / bpm_at(mid) }
  end
  if noquant then for i, k in ipairs(K) do k.pos = k.src end end   -- sem quantizar: batidas onde estão
  local shift = 0
  if K[1].pos < K[1].src - 0.001 then
    shift = K[1].src - K[1].pos
    for _, k in ipairs(K) do k.pos = k.pos + shift end
  end
  local anchor = K[1].pos > K[1].src + 0.001
  local pd = down_t + shift
  -- posição do "1" de referência: batida 'down_n' está em K[j]; usa o tempo do 1º trecho
  local barlen = bpb * 60 / b1
  local dpos = pd
  for i, m in ipairs(marks) do if m.n == down_n then dpos = K[i].pos end end
  local k = floor((item_pos + dpos) / barlen + 0.5)
  local new_pos = k * barlen - dpos
  while new_pos < -1e-9 do k = k + 1; new_pos = k * barlen - dpos end
  if new_pos < 0 then new_pos = 0 end
  -- marcadores de tempo: um por mudança, no compasso (batida "1") mais perto do início do trecho
  local tempos, last = { { pos = 0, bpm = b1 } }, b1
  for _, sg in ipairs(segs) do
    local b = M.rbpm(sg.bpm)
    if b ~= last and sg.t > marks[1].t then
      local best, bd
      for i, m in ipairs(marks) do
        local d = abs(m.t - sg.t) + (((m.n - down_n) % bpb == 0) and 0 or 1.5)
        if not bd or d < bd then best, bd = i, d end
      end
      if best and best > 1 and K[best].pos > tempos[#tempos].pos + 0.5 then
        tempos[#tempos + 1] = { pos = K[best].pos, bpm = b }
        last = b
      end
    end
  end
  local lastk = K[#K]
  return { knots = K, anchor = anchor, newpos_down = pd, down_pos = dpos, item_pos = new_pos, shift = shift, tempos = tempos,
           item_len = lastk.pos + (item_len - lastk.src) }
end

-- tempo de um ponto do áudio original -> posição dentro do item já ajustado
function M.map_time(plan, t)
  local K = plan.knots
  local pts = {}
  if plan.anchor then pts[1] = { src = 0, pos = 0 } end
  for _, k in ipairs(K) do pts[#pts + 1] = k end
  if t <= pts[1].src then return pts[1].pos - (pts[1].src - t) end
  local n = #pts
  if t >= pts[n].src then return pts[n].pos + (t - pts[n].src) end
  local lo, hi = 1, n
  while hi - lo > 1 do
    local mid = floor((lo + hi) / 2)
    if pts[mid].src <= t then lo = mid else hi = mid end
  end
  local a, b = pts[lo], pts[hi]
  return a.pos + (t - a.src) * (b.pos - a.pos) / (b.src - a.src)
end

function M.parse(path)
  local f = io.open(path, "r")
  if not f then return nil end
  local res = { marks = {}, secs = {}, segs = {} }
  for line in f:lines() do
    local key, rest = line:match("^(%S+)%s*(.*)$")
    if key == "bpb" then res.bpb = tonumber(rest)
    elseif key == "bpm" then res.bpm = tonumber(rest)
    elseif key == "dur" then res.dur = tonumber(rest)
    elseif key == "how" then res.how = rest
    elseif key == "engine" then res.engine = rest
    elseif key == "tempos" then res.tempos = rest
    elseif key == "down" then
      local t, n = rest:match("^(%S+)%s+(%S+)")
      res.down_t, res.down_n = tonumber(t), tonumber(n)
    elseif key == "mark" then
      local t, n = rest:match("^(%S+)%s+(%S+)")
      res.marks[#res.marks + 1] = { t = tonumber(t), n = tonumber(n) }
    elseif key == "seg" then
      local t, b = rest:match("^(%S+)%s+(%S+)")
      res.segs[#res.segs + 1] = { t = tonumber(t), bpm = tonumber(b) }
    elseif key == "sec" then
      local t, name = rest:match("^(%S+)%s+(.*)$")
      res.secs[#res.secs + 1] = { t = tonumber(t), name = name }
    end
  end
  f:close()
  return res
end

if not r.GetOS then return M end   -- carregado só para teste
local WIN = r.GetOS():match("Win") ~= nil
local SEP = WIN and "\\" or "/"

---------------------------------------------------------------------------
-- Texto
---------------------------------------------------------------------------
local function msg(s, title, kind) return r.MB(s, title or "AuroraBeat", kind or 0) end

local function home()
  return os.getenv("HOME") or os.getenv("USERPROFILE") or ""
end

-- Motor: a pasta "motor" ao lado do script (versão independente) ou, se não houver,
-- a do app AuroraBeat (que grava o caminho em ~/AuroraBeat/engine_path.txt)
local function find_engine()
  local own = script_dir .. "motor"
  if r.file_exists(own .. SEP .. "cli.py") then return own end
  local f = io.open(home() .. SEP .. "AuroraBeat" .. SEP .. "engine_path.txt", "r")
  if not f then return nil end
  f:read("l")
  local res = (f:read("l") or ""):gsub("[\r\n]", "")
  f:close()
  if res ~= "" and r.file_exists(res .. SEP .. "cli.py") then return res end
end

local function run_wait(cmd, ms)
  local out = r.ExecProcess(cmd, ms) or ""
  local rc, rest = out:match("^(%-?%d+)\n?(.*)$")
  return tonumber(rc), rest or out
end

local function find_python(res_dir)
  local own = res_dir .. SEP .. "py" .. SEP .. (WIN and "Scripts" .. SEP .. "python.exe" or "bin" .. SEP .. "python")
  if r.file_exists(own) then return own end
  local cands = WIN and { "py", "python" } or { "/usr/bin/python3", "/opt/homebrew/bin/python3", "/usr/local/bin/python3", "python3" }
  for _, p in ipairs(cands) do
    if p:find("[/\\]") == nil or r.file_exists(p) then
      local rc = run_wait('"' .. p .. '" -c "import sys;print(sys.version_info[0])"', 15000)
      if rc == 0 then return p end
    end
  end
end

-- numpy, onnxruntime (a rede neural), ffmpeg e certificados: ficam numa pasta ao lado do motor
-- (libs-<arquitetura>) e são instalados sozinhos na primeira vez
local function ensure_deps_system(py, res_dir, noask)
  local cli = '"' .. py .. '" -s "' .. res_dir .. SEP .. 'cli.py"'
  if run_wait(cli .. " --check", 90000) == 0 then return true end
  if not noask then
    local a = msg("Primeira vez: preciso instalar os componentes de análise (numpy, onnxruntime...). Leva alguns minutos e o REAPER pode ficar parado até terminar.\n\nInstalar agora?", "AuroraBeat", 4)
    if a ~= 6 then return false end
  end
  local _, arch = run_wait('"' .. py .. '" -c "import platform;print(platform.machine())"', 15000)
  arch = (arch or ""):gsub("%s", "")
  local target = '"' .. res_dir .. SEP .. "libs-" .. arch .. '"'
  local base = '"' .. py .. '" -m pip install -q --upgrade --target ' .. target .. " "
  local rc, o
  for _, np in ipairs({ "numpy", '"numpy<2"' }) do
    for _, ort in ipairs({ "onnxruntime", '"onnxruntime<1.18"', "onnxruntime==1.16.3", "onnxruntime==1.15.1", "onnxruntime==1.14.1" }) do
      rc, o = run_wait(base .. np .. " imageio-ffmpeg certifi " .. ort .. " 2>&1", 1200000)
      if run_wait(cli .. " --check", 90000) == 0 then return true end
    end
  end
  local rc2, o2 = run_wait(cli .. " --check", 90000)
  if rc2 == 0 then return true end
  msg("Não consegui instalar os componentes.\n\nPython usado: " .. py .. "\n\n" .. tostring(o2 or o):sub(-500))
  return false
end

-- Python PRÓPRIO (uv) dentro da pasta do motor: não depende do Python do Mac
local ORTS = { "onnxruntime", '"onnxruntime<1.20"', '"onnxruntime<1.18"', "onnxruntime==1.16.3", "onnxruntime==1.15.1" }

local function build_own_python(res_dir)
  local own = res_dir .. SEP .. "py" .. SEP .. "bin" .. SEP .. "python"
  local _, mach = run_wait("/usr/bin/uname -m", 10000)
  local uvt = (mach or ""):match("arm64") and "aarch64-apple-darwin" or "x86_64-apple-darwin"
  local uvdir = res_dir .. SEP .. "uv"
  local uv = uvdir .. SEP .. "uv"
  local tgz = res_dir .. SEP .. "uv.tgz"
  local pyinst = res_dir .. SEP .. "pyinst"
  local pydir = res_dir .. SEP .. "py"
  local log = {}
  local function step(name, cmd, ms)
    local rc, o = run_wait(cmd, ms)
    log[#log + 1] = name .. ": rc=" .. tostring(rc) .. " " .. tostring(o):gsub("%s+", " "):sub(-160)
    return rc == 0
  end
  if not r.file_exists(uv) then
    r.RecursiveCreateDirectory(uvdir, 0)
    if not step("baixar uv", '/usr/bin/curl -fsSL -o "' .. tgz .. '" "https://github.com/astral-sh/uv/releases/latest/download/uv-' .. uvt .. '.tar.gz"', 900000) then return nil, log end
    step("abrir uv", '/usr/bin/tar -xzf "' .. tgz .. '" -C "' .. uvdir .. '" --strip-components=1', 120000)
    os.remove(tgz)
    if not r.file_exists(uv) then return nil, log end
  end
  if not r.file_exists(pydir .. SEP .. "bin" .. SEP .. "python") then
    if not step("instalar python", '"' .. uv .. '" python install 3.11 --install-dir "' .. pyinst .. '"', 1800000) then return nil, log end
    local base
    local k = 0
    while true do
      local d = r.EnumerateSubdirectories(pyinst, k)
      if not d then break end
      if d:match("^cpython%-3%.11%.%d+") then base = pyinst .. SEP .. d; break end
      k = k + 1
    end
    if not base then log[#log + 1] = "python 3.11 não apareceu em " .. pyinst; return nil, log end
    if not step("criar venv", '"' .. uv .. '" venv --python "' .. base .. SEP .. "bin" .. SEP .. 'python3" "' .. pydir .. '"', 300000) then return nil, log end
  end
  local cli = '"' .. own .. '" -s "' .. res_dir .. SEP .. 'cli.py" --check'
  for _, ort in ipairs(ORTS) do
    step("componentes " .. ort, '"' .. uv .. '" pip install --python "' .. own .. '" numpy imageio-ffmpeg certifi ' .. ort, 1800000)
    local rc, o = run_wait(cli, 90000)
    log[#log + 1] = "check: " .. tostring(o):sub(-200)
    if rc == 0 then return own, log end
  end
  return nil, log
end

-- devolve o Python a usar (próprio, se possível) ou nil
local function ensure_python(res_dir)
  local own = res_dir .. SEP .. "py" .. SEP .. (WIN and "Scripts" .. SEP .. "python.exe" or "bin" .. SEP .. "python")
  local chk = ' -s "' .. res_dir .. SEP .. 'cli.py" --check'
  if r.file_exists(own) and run_wait('"' .. own .. '"' .. chk, 90000) == 0 then return own end
  local sys_py = find_python(res_dir)
  if sys_py and run_wait('"' .. sys_py .. '"' .. chk, 90000) == 0 then return sys_py end
  local a = msg("Primeira vez: preciso montar o ambiente de análise (Python + rede neural). Baixa algumas centenas de MB, leva alguns minutos e o REAPER pode ficar parado até terminar.\n\nPrecisa de internet. Continuar?", "AuroraBeat", 4)
  if a ~= 6 then return nil end
  if not WIN then
    local py, log = build_own_python(res_dir)
    if py then return py end
    local sys2 = sys_py and ensure_deps_system(sys_py, res_dir, true)
    if sys2 then return sys_py end
    msg("Não consegui montar o ambiente.\n\n" .. table.concat(log or {}, "\n"):sub(-700))
    return nil
  end
  if sys_py and ensure_deps_system(sys_py, res_dir, true) then return sys_py end
  return nil
end

---------------------------------------------------------------------------
-- Áudio do item -> WAV mono 22050 Hz (do jeito que o REAPER toca)
---------------------------------------------------------------------------
local function dump_wav(take, item, path, on_progress)
  local len = r.GetMediaItemInfo_Value(item, "D_LENGTH")
  local src = r.GetMediaItemTake_Source(take)
  local nch = min(2, max(1, r.GetMediaSourceNumChannels(src)))
  local sr, blk = 22050, 22050
  local acc = r.CreateTakeAudioAccessor(take)
  local buf = r.new_array(blk * nch)
  local total = floor(len * sr)
  local fh = assert(io.open(path, "wb"))
  fh:write("RIFF", string.pack("<I4", 36 + total * 2), "WAVEfmt ",
    string.pack("<I4I2I2I4I4I2I2", 16, 1, 1, sr, sr * 2, 2, 16), "data", string.pack("<I4", total * 2))
  local pos, ints = 0, {}
  local NB = 480
  local peaks = {}
  for i = 1, NB do peaks[i] = 0 end
  local bsz = total / NB
  while pos < total do
    local n = min(blk, total - pos)
    buf.clear()
    r.GetAudioAccessorSamples(acc, sr, nch, pos / sr, n, buf)
    local t = buf.table(1, n * nch)
    for i = 1, n do
      local v = nch == 2 and (t[2 * i - 1] + t[2 * i]) * 0.5 or t[i]
      if v > 1 then v = 1 elseif v < -1 then v = -1 end
      ints[i] = floor(v * 32767)
      local a = v < 0 and -v or v
      local bi = floor((pos + i - 1) / bsz) + 1
      if bi > NB then bi = NB end
      if a > peaks[bi] then peaks[bi] = a end
    end
    fh:write(string.pack("<" .. string.rep("i2", n), table.unpack(ints, 1, n)))
    pos = pos + n
    if on_progress and on_progress(pos / total) == false then break end
  end
  fh:close()
  r.DestroyAudioAccessor(acc)
  return peaks
end

---------------------------------------------------------------------------
-- Estado do item (para desfazer / refazer)
---------------------------------------------------------------------------
local function get_saved(item)
  local ok, s = r.GetSetMediaItemInfo_String(item, "P_EXT:" .. EXT, "", false)
  if not ok or s == "" then return nil end
  local pos, len, offs = s:match("^(%S+)|(%S+)|(%S+)$")
  if not pos then return nil end
  return { pos = tonumber(pos), len = tonumber(len), offs = tonumber(offs) }
end

local function restore(item, take, saved)
  r.DeleteTakeStretchMarkers(take, 0, r.GetTakeNumStretchMarkers(take))
  r.SetMediaItemInfo_Value(item, "D_POSITION", saved.pos)
  r.SetMediaItemInfo_Value(item, "D_LENGTH", saved.len)
  r.SetMediaItemTakeInfo_Value(take, "D_STARTOFFS", saved.offs)
  r.GetSetMediaItemInfo_String(item, "P_EXT:" .. EXT, "", true)
end

---------------------------------------------------------------------------
-- Aplicar
---------------------------------------------------------------------------
local function apply(item, take, res, bpm, with_sections, follow, extra, quant)
  local pos = r.GetMediaItemInfo_Value(item, "D_POSITION")
  local len = r.GetMediaItemInfo_Value(item, "D_LENGTH")
  local offs = r.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
  local plan
  if follow then
    plan = M.plan_var(res.marks, res.down_t, res.down_n, res.segs, res.bpb, pos, len, quant == false)
  else
    plan = M.plan(res.marks, res.down_t, res.down_n, bpm, res.bpb, pos, len, quant == false)
  end

  -- Modo local: o item FICA onde está e só o trecho dele mexe no mapa de tempo do projeto.
  -- (o resto do projeto - outros andamentos, marcadores, textos - não é tocado)
  plan.item_pos = pos
  local down_proj = pos + (plan.down_pos or plan.newpos_down)       -- onde o "1" cai no projeto
  local end_proj = pos + plan.item_len
  local pn, pd_, pt = r.TimeMap_GetTimeSigAtTime(0, max(0, pos - 0.001))   -- andamento de antes da música

  r.Undo_BeginBlock()
  r.PreventUIRefresh(1)
  r.GetSetMediaItemInfo_String(item, "P_EXT:" .. EXT, string.format("%.9f|%.9f|%.9f", pos, len, offs), true)

  -- limpa só os marcadores de tempo que caem dentro do trecho do item
  local zone_end = pos + max(len, plan.item_len)
  for i = r.CountTempoTimeSigMarkers(0) - 1, 0, -1 do
    local ok, tpos = r.GetTempoTimeSigMarker(0, i)
    if ok and tpos >= pos - 1e-6 and tpos <= zone_end + 1e-6 then r.DeleteTempoTimeSigMarker(0, i) end
  end
  -- a grade da música começa no "1" dela (compasso novo ali)
  local first_bpm = follow and plan.tempos[1].bpm or bpm
  r.SetTempoTimeSigMarker(0, -1, down_proj, -1, -1, first_bpm, res.bpb, 4, false)
  if follow then
    for i = 2, #plan.tempos do
      r.SetTempoTimeSigMarker(0, -1, pos + plan.tempos[i].pos, -1, -1, plan.tempos[i].bpm, 0, 0, false)
    end
  end
  -- no fim da música volta o andamento que o projeto tinha antes dela
  if pt and pt > 0 then r.SetTempoTimeSigMarker(0, -1, end_proj, -1, -1, pt, pn or 0, pd_ or 0, false) end

  if quant ~= false then
    r.DeleteTakeStretchMarkers(take, 0, r.GetTakeNumStretchMarkers(take))
    if plan.anchor then r.SetTakeStretchMarker(take, -1, 0, offs) end
    for _, k in ipairs(plan.knots) do r.SetTakeStretchMarker(take, -1, k.pos, offs + k.src) end
    r.SetMediaItemInfo_Value(item, "D_LENGTH", plan.item_len)
  end

  local nsec = 0
  if with_sections then
    for _, s in ipairs(res.secs) do
      local t = plan.item_pos + M.map_time(plan, s.t)
      if t >= 0 then r.AddProjectMarker2(0, false, t, 0, s.name, -1, 0); nsec = nsec + 1 end
    end
  end
  local extra_msg = extra and extra(plan)
  r.PreventUIRefresh(-1)
  r.UpdateArrange()
  r.UpdateTimeline()
  r.Undo_EndBlock(quant == false and "AuroraBeat: marcadores" or follow and "AuroraBeat: seguir andamentos" or ("AuroraBeat: BPM fixo " .. bpm), -1)
  return nsec, plan, extra_msg
end

-- Faixas de GPS (voz) e Click, alinhadas ao áudio já ajustado
local function make_guides(plan, res, item, py, res_dir, title, want_gps, want_click)
  local K = plan.knots
  local bpb = res.bpb or 4
  local base0 = plan.item_pos     -- as faixas começam onde o item começa (não no 0 do projeto)
  local ip = 0                    -- tempos relativos ao início do item
  local total = plan.item_len
  -- tempo de cada batida (n -> posição no projeto)
  local tb, nb = {}, {}   -- tempos e números
  local function push(t, n) tb[#tb + 1] = t; nb[#nb + 1] = n end
  local m1, m2 = res.marks[1], res.marks[2]
  local p1 = (K[2].pos - K[1].pos) / max(1, res.marks[2].n - res.marks[1].n)
  local t, n = K[1].pos - p1, res.marks[1].n - 1
  local back = {}
  while ip + t >= 0 and #back < 4000 do back[#back + 1] = { ip + t, n }; t = t - p1; n = n - 1 end
  for i = #back, 1, -1 do push(back[i][1], back[i][2]) end
  for i = 1, #K do
    local a, b = K[i], K[i + 1]
    if b then
      local dn = res.marks[i + 1].n - res.marks[i].n
      for j = 0, dn - 1 do push(ip + a.pos + (b.pos - a.pos) * j / dn, res.marks[i].n + j) end
    else
      local pl = (K[#K].pos - K[#K - 1].pos) / max(1, res.marks[#K].n - res.marks[#K - 1].n)
      local tt, nn = a.pos, res.marks[i].n
      while ip + tt < total do push(ip + tt, nn); tt = tt + pl; nn = nn + 1 end
    end
  end
  local gdir = home() .. SEP .. "AuroraBeat" .. SEP .. "guias"
  r.RecursiveCreateDirectory(gdir, 0)
  local tag = (title:gsub("[^%w%-_ ]", ""):sub(1, 40)) .. " " .. os.time()
  local inp = gdir .. SEP .. "guia_" .. os.time() .. ".txt"
  local f = io.open(inp, "w")
  if not f then return "Não consegui gravar em " .. gdir end
  f:write("bpb ", bpb, "\ntotal ", string.format("%.4f", total), "\n")
  f:write("gps ", want_gps and 1 or 0, "\nclick ", want_click and 1 or 0, "\n")
  for i = 1, #tb do f:write(string.format("beat %.5f %d\n", tb[i], ((nb[i] - res.down_n) % bpb == 0) and 1 or 0)) end
  for _, sc in ipairs(res.secs) do
    local st = ip + M.map_time(plan, sc.t)
    local best, bd
    for i = 1, #tb do
      local d = abs(tb[i] - st) + (((nb[i] - res.down_n) % bpb == 0) and 0 or 0.35 * (60 / 120))
      if not bd or d < bd then best, bd = i, d end
    end
    if best then f:write("sec ", best - 1, " ", sc.name, "\n") end
  end
  f:close()
  local base = inp:gsub("%.txt$", "")
  local gwav, cwav = gdir .. SEP .. tag .. " GPS.wav", gdir .. SEP .. tag .. " Click.wav"
  local lg = gdir .. SEP .. "ultimo_log_guias.txt"
  os.remove(base .. ".fim.txt")
  local cmd = string.format('"%s" -s "%s%scli.py" --guides "%s" "%s" "%s" "%s"', py, res_dir, SEP, inp, gwav, cwav, lg)
  run_wait(cmd, 300000)
  local ff = io.open(base .. ".fim.txt", "r")
  local st = ff and (ff:read("l") or "") or "sem resposta"
  if ff then ff:close() end
  if not _G.BC_KEEP then os.remove(inp) end; os.remove(base .. ".fim.txt"); os.remove(base .. ".prog.txt")
  if st ~= "ok" then return "As faixas de GPS/Click não foram criadas: " .. st end
  local function add_track(name, path)
    if not r.file_exists(path) then return false end
    local idx = r.CountTracks(0)
    r.InsertTrackAtIndex(idx, true)
    local tr = r.GetTrack(0, idx)
    r.GetSetMediaTrackInfo_String(tr, "P_NAME", name, true)
    local it = r.AddMediaItemToTrack(tr)
    local tk = r.AddTakeToMediaItem(it)
    r.SetMediaItemTake_Source(tk, r.PCM_Source_CreateFromFile(path))
    r.SetMediaItemInfo_Value(it, "D_POSITION", base0)
    r.SetMediaItemInfo_Value(it, "D_LENGTH", total)
    r.GetSetMediaItemTakeInfo_String(tk, "P_NAME", name, true)
    r.UpdateItemInProject(it)
    return true
  end
  local made = {}
  if want_gps and add_track("AuroraBeat GPS", gwav) then made[#made + 1] = "GPS" end
  if want_click and add_track("AuroraBeat Click", cwav) then made[#made + 1] = "Click" end
  r.Main_OnCommand(40047, 0)   -- cria as ondas (peaks) que faltam: sem isso o item aparece cinza
  return nil, made
end

local function fmt(v)
  if abs(v - floor(v + 0.5)) < 0.005 then return tostring(floor(v + 0.5)) end
  return string.format("%.2f", v)
end

---------------------------------------------------------------------------
-- Rodar: exporta, analisa em outro processo (janelinha de progresso), aplica
---------------------------------------------------------------------------
---------------------------------------------------------------------------
-- Interface (gfx): mesmo visual do app AuroraBeat
---------------------------------------------------------------------------
local BASE_W, BASE_H = 560, 686
local C = { bg = 0x0e1014, panel = 0x161920, panel2 = 0x1c2029, line = 0x2a2f3b, text = 0xe9ecf2, dim = 0x8c94a6,
            amber = 0xf5a524, teal = 0x2dd4bf, red = 0xef4444, green = 0x84cc16, violet = 0xa78bfa, blue = 0x60a5fa,
            dark = 0x10141a }
local SEC_COL = { ["Introdução"] = 0x2dd4bf, ["Verso"] = 0x84cc16, ["Pré-refrão"] = 0x60a5fa, ["Refrão"] = 0xf5a524,
                  ["Ponte"] = 0xa78bfa, ["Virada"] = 0xfb7185, ["Final"] = 0xcbd5e1 }
local function sec_color(name)
  if SEC_COL[name] then return SEC_COL[name] end
  if name:match("^Solo") then return 0xf472b6 end
  return 0xcbd5e1
end

local ui = { oy = 0, s = 1, press = nil, prev_cap = 0, click = nil, mode = "analyze", pct = 0, label = "Iniciando...",
             edit = nil, bpm = 120, sections_on = true, follow = false, gps = true, click = true, quant = true, t0 = 0 }

local function col(hex, a) gfx.set(((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255, a or 1) end
local function rect(x, y, w, h, c, a) col(c, a); local s = ui.s; gfx.rect(x * s, y * s, w * s, h * s, 1) end
local function mix(c1, c2, a)
  local function ch(sh) return floor(((c1 >> sh) & 255) * a + ((c2 >> sh) & 255) * (1 - a) + 0.5) end
  return (ch(16) << 16) | (ch(8) << 8) | ch(0)
end
local function rrect(x, y, w, h, rad, c, a, bgc)
  local s = ui.s
  y = y + ui.oy
  if a and a < 1 then c = mix(c, bgc or C.panel, a) end   -- sem alpha de verdade: evita "dobrar" onde as formas se sobrepõem
  col(c)
  x, y, w, h, rad = x * s, y * s, w * s, h * s, min(rad * s, h * s / 2)
  gfx.rect(x + rad, y, w - 2 * rad, h, 1)
  gfx.rect(x, y + rad, w, h - 2 * rad, 1)
  gfx.circle(x + rad, y + rad, rad, 1, 1); gfx.circle(x + w - rad - 1, y + rad, rad, 1, 1)
  gfx.circle(x + rad, y + h - rad - 1, rad, 1, 1); gfx.circle(x + w - rad - 1, y + h - rad - 1, rad, 1, 1)
end
local function rborder(x, y, w, h, rad, c, a)
  local s = ui.s
  y = y + ui.oy
  col(c, a); gfx.roundrect(x * s, y * s, w * s, h * s, rad * s, 1)
end
local BOLD = string.byte("b")
local function font(size, bold) gfx.setfont(1, "Arial", floor(size * ui.s + 0.5), bold and BOLD or 0) end
local function tw(str, size, bold) font(size, bold); return gfx.measurestr(str) / ui.s end
local function text(x, y, str, size, c, bold, a)
  font(size, bold); col(c, a); gfx.x, gfx.y = x * ui.s, (y + ui.oy) * ui.s; gfx.drawstr(str)
end
local function ctext(x, y, w, str, size, c, bold, a) text(x + (w - tw(str, size, bold)) / 2, y, str, size, c, bold, a) end
local function fit(str, size, w, bold)
  if tw(str, size, bold) <= w then return str end
  while #str > 1 and tw(str .. "…", size, bold) > w do str = str:sub(1, #str - 1) end
  return str .. "…"
end
local function wrap(str, size, w, maxl)
  local lines, cur = {}, ""
  for word in str:gmatch("%S+") do
    local t = cur == "" and word or (cur .. " " .. word)
    if tw(t, size) <= w then cur = t else lines[#lines + 1] = cur; cur = word end
  end
  if cur ~= "" then lines[#lines + 1] = cur end
  if maxl and #lines > maxl then lines = { table.unpack(lines, 1, maxl) }; lines[maxl] = lines[maxl] .. "…" end
  return lines
end
local function mmss(t) t = floor(t + 0.5); return string.format("%d:%02d", floor(t / 60), t % 60) end

local function inside(x, y, w, h)
  local mx, my = gfx.mouse_x / ui.s, gfx.mouse_y / ui.s
  y = y + ui.oy
  return mx >= x and mx <= x + w and my >= y and my <= y + h
end
-- botão: kind = "primary" | "ghost" | "chip" | "chip_on"; devolve true no clique
local function button(id, x, y, w, h, label, kind, size)
  local hot = inside(x, y, w, h)
  if hot and ui.down_edge then ui.press = id end
  local clicked = ui.up_edge and ui.press == id and hot
  size = size or 13
  if kind == "none" then
    -- só a área de clique
  elseif kind == "primary" then
    rrect(x, y, w, h, 9, hot and 0xffb84a or C.amber)
    ctext(x, y + (h - size) / 2 - 1, w, label, size, C.dark, true)
  elseif kind == "chip_on" then
    rrect(x, y, w, h, 8, C.amber, 0.18); rborder(x, y, w, h, 8, C.amber)
    ctext(x, y + (h - size) / 2 - 1, w, label, size, C.amber, true)
  elseif kind == "chip" then
    rrect(x, y, w, h, 8, hot and 0x252a36 or C.panel2); rborder(x, y, w, h, 8, C.line)
    ctext(x, y + (h - size) / 2 - 1, w, label, size, C.text, true)
  else
    rrect(x, y, w, h, 9, hot and 0x252a36 or C.panel2); rborder(x, y, w, h, 9, C.line)
    ctext(x, y + (h - size) / 2 - 1, w, label, size, C.text, true)
  end
  return clicked
end

local function card(x, y, w, h, title)
  rrect(x, y, w, h, 12, C.panel); rborder(x, y, w, h, 12, C.line)
  if title then text(x + 18, y + 14, title:upper(), 10, C.dim, true) end
end

local function header(sub)
  -- selo laranja com "ondas"
  rrect(24, 20, 44, 44, 11, C.amber)
  local hs = { 10, 20, 28, 16, 24, 12 }
  for i, hh in ipairs(hs) do rrect(29 + (i - 1) * 6, 42 - hh / 2, 4, hh, 2, C.dark) end
  text(80, 20, "Aurora", 22, C.text, true)
  text(80 + tw("Aurora", 22, true), 20, "Beat", 22, C.amber, true)
  text(80 + tw("AuroraBeat", 22, true) + 8, 28, "Detect", 14, C.dim, true)
  text(80, 46, fit(sub or "", 12, 330), 12, C.dim)
  local v = "v" .. VERSAO
  text(BASE_W - 24 - tw(v, 11), 28, v, 11, C.dim)
end

-- aviso curto de detalhes técnicos (só serve para eu entender um problema)
local function diag_lines(py, res_dir, logf, now)
  local lf = io.open(logf, "r")
  local ltxt = lf and (lf:read("a") or "") or "(Python ainda não abriu o log)"
  if lf then lf:close() end
  local ln = {}
  for l in ltxt:gmatch("[^\r\n]+") do ln[#ln + 1] = l end
  local dl = { string.format("%.0f s | %s", now - ui.t0, py:sub(-48)) }
  for k = max(1, #ln - 1), #ln do dl[#dl + 1] = ln[k]:sub(1, 80) end
  return dl, lf ~= nil
end

local function draw_analyzing(diag)
  card(24, 88, BASE_W - 48, 380)
  -- mini "ondas" animadas
  local t = r.time_precise()
  for k = 0, 8 do
    local hh = 10 + 22 * abs(math.sin(t * 2.2 + k * 0.7))
    rrect(BASE_W / 2 - 54 + k * 12, 150 - hh / 2, 6, hh, 3, C.amber)
  end
  ctext(24, 188, BASE_W - 48, "Analisando a música", 20, C.text, true)
  ctext(24, 220, BASE_W - 48, fit(ui.label or "", 13, BASE_W - 90), 13, C.dim)
  local bx, by, bw, bh = 56, 266, BASE_W - 112, 14
  rrect(bx, by, bw, bh, 7, C.panel2); rborder(bx, by, bw, bh, 7, C.line)
  local now = r.time_precise()
  local dt = min(0.25, now - (ui.last_t or now))
  ui.last_t = now
  local tgt, sh = ui.pct or 0, ui.shown or 0
  if tgt > sh then sh = sh + (tgt - sh) * (1 - math.exp(-dt / 0.35)) end        -- alcança o valor real
  sh = sh + (94 - sh) * (1 - math.exp(-dt / 45))                                -- e vai subindo devagar nas etapas longas
  ui.shown = max(ui.shown or 0, min(99, sh))
  local fw = max(bh, bw * ui.shown / 100)
  rrect(bx, by, fw, bh, 7, C.amber)
  if ui.shown > 4 then
    local sx = max(0, ((t * 0.8) % 1) * fw - 40)
    rrect(bx + sx, by, min(40, fw - sx), bh, 7, 0xffd58a, 0.35, C.amber)
  end
  ctext(24, 294, BASE_W - 48, string.format("%d%%", floor(ui.shown)), 14, C.amber, true)
  ctext(24, 332, BASE_W - 48, "O áudio fica no seu computador; nada é enviado.", 11, C.dim)
  if diag then
    for k, d in ipairs(diag) do text(44, 408 + (k - 1) * 14, fit(d, 10, BASE_W - 90), 10, 0x5b6478) end
  end
  text(24, BASE_H - 34, "Esc cancela", 11, C.dim)
end

local function draw_error()
  card(24, 88, BASE_W - 48, 330)
  text(44, 108, "Não deu certo", 18, C.red, true)
  local y = 142
  for _, para in ipairs(ui.err_lines or {}) do
    for _, l in ipairs(wrap(para, 12, BASE_W - 100, 4)) do text(44, y, l, 12, C.text); y = y + 17 end
    y = y + 8
    if y > 390 then break end
  end
  if button("close", BASE_W - 24 - 140, BASE_H - 62, 140, 38, "Fechar", "ghost") then ui.finish = "close" end
end

local function distinct_tempos(res)
  local seen, out = {}, {}
  for v in (res.tempos or ""):gmatch("%S+") do
    local n = floor((tonumber(v) or 0) + 0.5)
    if n > 0 and not seen[n] then seen[n] = true; out[#out + 1] = n end
  end
  return out
end

local function commit_edit()
  if ui.edit and ui.edit ~= "" then
    local v = tonumber(ui.edit)
    if v and v >= 30 and v <= 300 then ui.bpm = v end
  end
  ui.edit = nil
end

local function draw_wave(res)
  card(24, 88, BASE_W - 48, 92, nil)
  local x0, W, cy, hh = 40, BASE_W - 80, 128, 22
  local dur = res.dur or 1
  local function tx(t) return x0 + max(0, min(1, t / dur)) * W end
  -- faixas das seções (cores do app, bem suaves)
  for i, sc in ipairs(res.secs) do
    local nx = res.secs[i + 1] and res.secs[i + 1].t or dur
    local a, b = tx(sc.t), tx(nx)
    if b - a > 1 then rrect(a, 100, b - a, 52, 3, sec_color(sc.name), 0.16) end
  end
  -- batidas: linhas de compasso (1 a cada compasso) se houver espaço
  local bpb = max(1, res.bpb or 4)
  local step = W / max(1, #res.marks)
  for _, m in ipairs(res.marks) do
    local isdown = ((m.n - (res.down_n or 0)) % bpb) == 0
    if isdown then
      col(C.teal, 0.35); gfx.line(tx(m.t) * ui.s, (100 + ui.oy) * ui.s, tx(m.t) * ui.s, (152 + ui.oy) * ui.s)
    end
  end
  -- onda
  local pk = ui.peaks
  if pk then
    col(C.amber, 0.9)
    local n = #pk
    local mx = 0.0001
    for i = 1, n do if pk[i] > mx then mx = pk[i] end end
    for i = 1, n do
      local h = max(1, (pk[i] / mx) ^ 1.3 * hh)
      local x = (x0 + (i - 1) / n * W) * ui.s
      gfx.line(x, (cy - h + ui.oy) * ui.s, x, (cy + h + ui.oy) * ui.s)
    end
  end
  -- mudanças de andamento
  local last, y2 = nil, 162
  for i, sg in ipairs(res.segs) do
    local f0 = floor(sg.bpm)
    local b = (sg.bpm - f0 > 0.75) and f0 + 1 or f0
    if b ~= last then
      local x = tx(sg.t)
      if i > 1 then
        col(C.red, 0.9)
        gfx.line(x * ui.s, (100 + ui.oy) * ui.s, x * ui.s, (172 + ui.oy) * ui.s)
      end
      local lb = tostring(b) .. " BPM"
      local w = tw(lb, 10, true) + 12
      local px = min(x + 2, x0 + W - w)
      rrect(px, y2 - 1, w, 15, 7, i > 1 and C.red or C.panel2, i > 1 and 0.3 or 1)
      text(px + 6, y2 + 1, lb, 10, i > 1 and C.text or C.dim, true)
      last = b
    end
  end
  text(x0, 90, "ÁUDIO", 10, C.dim, true)
end

local function draw_ready(res)
  if _G.BC_FORCE_FOLLOW then ui.follow = true end
  if _G.BC_FORCE_NOQUANT then ui.quant = false end
  if _G.BC_FORCE_SEC then ui.edit_sec = _G.BC_FORCE_SEC; _G.BC_FORCE_SEC = nil end
  ui.oy = 0
  draw_wave(res)
  ui.oy = 100
  -- 1) detectado
  local tl0 = distinct_tempos(res)
  local multi = #tl0 > 1
  local D = multi and 20 or 0
  card(24, 88, BASE_W - 48, 108 + D, "Detectado")
  if not multi then ui.follow = false end
  text(44, 118, fmt(res.bpm), 46, C.text, true)
  text(44 + tw(fmt(res.bpm), 46, true) + 8, 144, "BPM", 14, C.dim, true)
  local tl = distinct_tempos(res)
  local l1 = #tl > 1 and ("Muda de andamento: " .. table.concat(tl, " · ")) or "Andamento constante"
  local l2 = "Compasso " .. tostring(res.bpb or 4) .. "/4 · " .. tostring(#res.marks) .. " batidas ajustáveis"
  local l3 = (res.engine == "rede") and "Batidas pela rede neural" or "Detector clássico (sem a rede neural)"
  local rx = 290
  text(rx, 104, fit(l1, 12, BASE_W - rx - 40), 12, C.text)
  text(rx, 122, fit(l2, 12, BASE_W - rx - 40), 12, C.dim)
  text(rx, 140, fit(l3, 12, BASE_W - rx - 40), 12, C.dim)

  if multi then
    local wchip = (BASE_W - 48 - 36 - 8) / 2
    if button("m_fixo", 44, 168, wchip, 26, "Um BPM só (BPM fixo)", not ui.follow and "chip_on" or "chip", 12) then ui.follow = false end
    if button("m_seg", 44 + wchip + 8, 168, wchip, 26, "Seguir as mudanças de andamento", ui.follow and "chip_on" or "chip", 12) then ui.follow = true; ui.edit = nil end
  end
  ui.oy = 100 + D

  -- 2) BPM fixo (ou lista de andamentos)
  if ui.follow then
    card(24, 204, BASE_W - 48, 142, "ANDAMENTOS DESTA MÚSICA")
    if not ui.parts then
      ui.parts, ui.segbpm = {}, {}
      local lastb
      for _, sg in ipairs(res.segs) do
        local bb = M.rbpm(sg.bpm)
        if bb ~= lastb then ui.parts[#ui.parts + 1] = { t = sg.t, det = bb }; ui.segbpm[#ui.parts] = bb; lastb = bb end
      end
    end
    local ly = 234
    for i, pt in ipairs(ui.parts) do
      if i > 4 then text(44, ly + 2, "+" .. (#ui.parts - 4) .. " trechos seguem o andamento detectado", 11, C.dim); break end
      text(44, ly + 4, mmss(pt.t), 12, C.dim, true)
      if button("sm" .. i, 100, ly, 30, 24, "−", "ghost", 14) then ui.segbpm[i] = max(30, ui.segbpm[i] - 1) end
      ctext(134, ly + 3, 70, tostring(ui.segbpm[i]) .. " BPM", 13, ui.segbpm[i] == pt.det and C.text or C.amber, true)
      if button("sp" .. i, 208, ly, 30, 24, "+", "ghost", 14) then ui.segbpm[i] = min(300, ui.segbpm[i] + 1) end
      text(252, ly + 5, "detectado " .. pt.det, 11, C.dim)
      ly = ly + 26
    end
    text(380, 240, "Cada trecho é quantizado", 11, C.dim)
    text(380, 256, "no BPM escolhido e o projeto", 11, C.dim)
    text(380, 272, "ganha um marcador de tempo.", 11, C.dim)
  else
  card(24, 204, BASE_W - 48, 142, "BPM FIXO DESTA MÚSICA")
  if button("minus", 44, 230, 54, 58, "−", "ghost", 22) then commit_edit(); ui.bpm = max(30, ui.bpm - 1) end
  local fx, fw = 108, 170
  rrect(fx, 230, fw, 58, 11, 0x0b0d11); rborder(fx, 230, fw, 58, 11, ui.edit and C.amber or C.line)
  local shown = ui.edit or fmt(ui.bpm)
  local caret = (ui.edit and floor(r.time_precise() * 2) % 2 == 0) and "|" or ""
  ctext(fx, 236, fw, shown .. caret, 38, ui.edit and C.amber or C.text, true)
  if button("plus", 288, 230, 54, 58, "+", "ghost", 22) then commit_edit(); ui.bpm = min(300, ui.bpm + 1) end
  text(366, 236, "↑ ↓ ajustam 1 BPM", 11, C.dim)
  text(366, 254, "Digite um número e", 11, C.dim)
  text(366, 268, "tecle Enter para aplicar", 11, C.dim)
  -- atalhos: detectado, metade, dobro
  local base = floor(res.bpm + 0.5)
  local opts = { { "Detectado " .. fmt(res.bpm), res.bpm }, { "½×  " .. fmt(res.bpm / 2), floor(res.bpm / 2 + 0.5) },
                 { "2×  " .. fmt(res.bpm * 2), floor(res.bpm * 2 + 0.5) } }
  local cx = 44
  for i, o in ipairs(opts) do
    local w = tw(o[1], 12, true) + 28
    local on = abs(ui.bpm - o[2]) < 0.01 and not ui.edit
    if button("opt" .. i, cx, 300, w, 30, o[1], on and "chip_on" or "chip", 12) then ui.edit = nil; ui.bpm = o[2] end
    cx = cx + w + 8
  end
  end

  -- 3) seções
  local ns = #res.secs
  card(24, 358, BASE_W - 48, 150 - D, nil)
  local on = ui.sections_on and ns > 0
  rrect(44, 372, 20, 20, 6, on and C.amber or C.panel2); rborder(44, 372, 20, 20, 6, on and C.amber or C.line)
  if on then
    col(C.dark)
    for d = 0, 1 do
      gfx.line((49 + d * 0.8) * ui.s, (382 + ui.oy) * ui.s, (53 + d * 0.8) * ui.s, (386 + ui.oy) * ui.s)
      gfx.line((53 + d * 0.8) * ui.s, (386 + ui.oy) * ui.s, (60 + d * 0.8) * ui.s, (377 + ui.oy) * ui.s)
    end
  end
  local lbl = ns > 0 and ("Marcar as seções (" .. ns .. ")") or "Nenhuma seção reconhecida"
  text(74, 374, lbl, 13, ns > 0 and C.text or C.dim, true)
  if ns > 0 and button("tog", 44, 366, 270, 32, "", "none") then ui.sections_on = not ui.sections_on end
  do
    local gx = BASE_W - 44 - 58
    if button("tclick", gx, 369, 58, 26, "Click", ui.click and "chip_on" or "chip", 12) then ui.click = not ui.click end
    gx = gx - 58 - 6
    if ns > 0 and button("tgps", gx, 369, 58, 26, "GPS", ui.gps and "chip_on" or "chip", 12) then ui.gps = not ui.gps end
    gx = gx - 92 - 6
    if button("tquant", gx, 369, 92, 26, "Quantizar", ui.quant and "chip_on" or "chip", 12) then ui.quant = not ui.quant end
  end
  if ns > 0 then
    local cx2, cy = 44, 406
    for i, sc in ipairs(res.secs) do
      local label = sc.name .. "  " .. mmss(sc.t)
      local w = tw(label, 11, true) + 26
      if cx2 + w > BASE_W - 44 then cx2 = 44; cy = cy + 26 end
      if cy > 474 then text(cx2, cy + 5, "+" .. (ns - i + 1) .. " …", 11, C.dim); break end
      local cc = sec_color(sc.name)
      rrect(cx2, cy, w, 22, 11, cc, on and 0.16 or 0.07); rrect(cx2 + 8, cy + 7, 8, 8, 4, cc, on and 1 or 0.4)
      text(cx2 + 20, cy + 4, label, 11, on and C.text or C.dim, true)
      if button("sec" .. i, cx2, cy, w, 22, "", "none") then ui.edit_sec = i end
      cx2 = cx2 + w + 6
    end
  end

  if ns > 0 and ui.quant ~= nil then text(44, 462, "clique numa seção para trocar o nome ou remover", 10, C.dim) end

  -- botões
  ui.oy = 0
  if button("cancel", 24, BASE_H - 62, 130, 40, "Cancelar", "ghost") then ui.finish = "close" end
  if button("apply", BASE_W - 24 - 250, BASE_H - 62, 250, 40, (not ui.quant) and "Aplicar sem esticar o áudio" or (ui.follow and "Aplicar andamentos" or "Aplicar BPM fixo"), "primary", 14) then
    commit_edit(); ui.finish = "apply"
  end
  ctext(0, BASE_H - 18, BASE_W, "Ctrl+Z desfaz tudo de uma vez.", 10, C.dim)
end

-- uma rodada de interface: entrada + desenho. Devolve "close" | "apply" | nil
local function ui_frame(extra)
  local w, h = gfx.w, gfx.h
  ui.s = max(0.5, min(w / BASE_W, h / BASE_H))
  local cap = gfx.mouse_cap & 1
  ui.down_edge = cap == 1 and ui.prev_cap == 0
  ui.up_edge = cap == 0 and ui.prev_cap == 1
  ui.prev_cap = cap
  ui.finish = nil
  gfx.set(((C.bg >> 16) & 255) / 255, ((C.bg >> 8) & 255) / 255, (C.bg & 255) / 255, 1)
  gfx.rect(0, 0, w, h, 1)
  if _G.BC_DEBUG_MODE then _G.BC_DEBUG_MODE(ui.mode) end
  header(extra and extra.sub)
  if ui.mode == "analyze" then draw_analyzing(extra and extra.diag)
  elseif ui.mode == "error" then draw_error()
  else draw_ready(extra.res) end
  if ui.up_edge then ui.press = nil end
  if ui.edit_sec and extra and extra.res then
    local res, i = extra.res, ui.edit_sec
    ui.edit_sec = nil
    local sc = res.secs[i]
    if sc then
      local names = { "Introdução", "Verso", "Pré-refrão", "Refrão", "Ponte", "Solo", "Virada", "Final" }
      local parts = {}
      for k, nm in ipairs(names) do parts[k] = (nm == sc.name and "!" or "") .. nm end
      local menu = table.concat(parts, "|") .. "||Remover esta seção"
      gfx.x, gfx.y = gfx.mouse_x, gfx.mouse_y
      local pick = gfx.showmenu(menu)
      if pick >= 1 and pick <= #names then sc.name = names[pick]
      elseif pick == #names + 1 then table.remove(res.secs, i) end
    end
  end

  local ch = gfx.getchar()
  if ch < 0 then return "close" end
  if ch == 27 then
    if ui.edit then ui.edit = nil else return "close" end
  elseif ui.mode == "ready" then
    if ch == 13 then
      if ui.edit then commit_edit() else ui.finish = "apply" end
    elseif ch == 8 then
      if ui.edit then ui.edit = ui.edit:sub(1, -2); if ui.edit == "" then ui.edit = nil end end
    elseif (ch >= 48 and ch <= 57) or ch == 46 or ch == 44 then
      local c = ch == 44 and "." or string.char(ch)
      if not ui.edit then ui.edit = "" end
      if #ui.edit < 6 and not (c == "." and ui.edit:find("%.")) then ui.edit = ui.edit .. c end
    elseif ch == 30064 then commit_edit(); ui.bpm = min(300, ui.bpm + 1)
    elseif ch == 1685026670 then commit_edit(); ui.bpm = max(30, ui.bpm - 1) end
  elseif ui.mode == "error" and (ch == 13) then ui.finish = "close" end
  gfx.update()
  return ui.finish
end

local function main()
  local item = r.GetSelectedMediaItem(0, 0)
  if not item then return msg("Selecione o item de áudio da música e rode de novo.") end
  local take = r.GetActiveTake(item)
  if not take or r.TakeIsMIDI(take) then return msg("O item selecionado precisa ser de áudio.") end
  if r.CountSelectedMediaItems(0) > 1 then return msg("Selecione só UM item por vez.") end

  local res_dir = find_engine()
  if not res_dir then
    return msg("Não achei a pasta \"motor\" ao lado do script.\n\nMantenha a pasta inteira (script + motor) junta, ou abra o app AuroraBeat uma vez.", "AuroraBeat", 0)
  end
  local py = ensure_python(res_dir)
  if not py then return end

  local saved = get_saved(item)
  if saved then
    local a = msg("Esta música já foi ajustada pelo AuroraBeat.\n\nSim = desfazer o ajuste (volta como estava)\nNão = refazer do zero (apaga o ajuste antigo e analisa de novo)", "AuroraBeat", 3)
    if a == 2 then return end
    r.Undo_BeginBlock(); restore(item, take, saved); r.UpdateArrange(); r.Undo_EndBlock("AuroraBeat: desfazer ajuste", -1)
    if a == 6 then return end
  elseif r.GetTakeNumStretchMarkers(take) > 0 or abs(r.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE") - 1) > 1e-9 then
    local a = msg("Este item já tem stretch markers ou taxa de reprodução diferente de 1.\n\nO ajuste precisa começar do áudio original. Remover isso e continuar?", "AuroraBeat", 4)
    if a ~= 6 then return end
    local len = r.GetMediaItemInfo_Value(item, "D_LENGTH")
    local rate = r.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE")
    r.DeleteTakeStretchMarkers(take, 0, r.GetTakeNumStretchMarkers(take))
    r.SetMediaItemTakeInfo_Value(take, "D_PLAYRATE", 1)
    r.SetMediaItemInfo_Value(item, "D_LENGTH", len * rate)
  end

  local dir = r.GetResourcePath() .. SEP .. "Data" .. SEP .. "AuroraBeat" .. SEP
  r.RecursiveCreateDirectory(dir, 0)
  local i = 0
  while true do   -- limpa restos de rodadas antigas
    local f = r.EnumerateFiles(dir, i)
    if not f then break end
    if f:match("^guia") then os.remove(dir .. f) else i = i + 1 end
  end
  local name = string.format("guia-%d", floor(r.time_precise() * 1000) % 1000000000)
  local wav, out = dir .. name .. ".wav", dir .. name .. ".txt"
  local base = dir .. name
  local title = (r.GetTakeName(take) or ""):gsub("%.%w+$", ""):gsub('"', "")
  if title == "" then title = "musica" end
  local ilen = r.GetMediaItemInfo_Value(item, "D_LENGTH")
  local sub = title .. "  ·  " .. mmss(ilen)
  local function cleanup()
    for _, ext in ipairs({ ".wav", ".txt", ".prog.txt", ".fim.txt" }) do os.remove(base .. ext) end
  end

  gfx.ext_retina = 1
  gfx.init("AuroraBeat Detect " .. VERSAO, BASE_W, BASE_H)
  ui.t0 = r.time_precise()
  ui.peaks = nil
  ui.mode, ui.pct, ui.label = "analyze", 0, "Lendo o áudio do REAPER..."
  ui.shown, ui.last_t = 0, nil

  -- 1) exporta o áudio do item (a janela já aparece, com a barra andando)
  local aborted = false
  local peaks = dump_wav(take, item, wav, function(p)
    ui.pct, ui.label = floor(p * 8), "Lendo o áudio do REAPER..."
    if ui_frame({ sub = sub, diag = nil }) == "close" then aborted = true; return false end
  end)
  if aborted then cleanup(); gfx.quit(); return end
  ui.peaks = peaks

  -- 2) motor em outro processo
  local logf = dir .. "ultimo_log.txt"
  local cmd = string.format('"%s" -s "%s%scli.py" "%s" "%s" "%s" "%s"', py, res_dir, SEP, wav, out, title, logf)
  os.remove(logf)
  r.ExecProcess(cmd, -1)
  local function log_tail()
    local f = io.open(logf, "r")
    if not f then return "(sem log: o Python nem abriu - caminho: " .. py .. ")" end
    local txt = f:read("a") or ""
    f:close()
    txt = txt:gsub("%s+$", "")
    return txt == "" and "(log vazio)" or txt:sub(-500)
  end
  local t0, seen, last_prog, sync_tried, res = r.time_precise(), r.time_precise(), nil, false, nil
  ui.t0 = t0

  local function fail(msgs)
    cleanup()
    ui.mode, ui.err_lines = "error", msgs
  end

  local function loop()
    local now = r.time_precise()
    if ui.mode == "analyze" then
      local pf = io.open(base .. ".prog.txt", "r")
      if pf then
        local l1, l2 = pf:read("l"), pf:read("l")
        pf:close()
        if l1 ~= last_prog then last_prog, seen = l1, now end
        ui.pct = max(8, tonumber((l1 or ""):match("^(%d+)")) or 0)
        if l2 and l2 ~= "" then ui.label = l2 end
      else
        ui.label = "Iniciando o motor de análise..."
      end
      local diag, has_log = diag_lines(py, res_dir, logf, now)
      local act = ui_frame({ sub = sub, diag = diag })
      if act == "close" then cleanup(); gfx.quit(); return end

      -- o Python não abriu em segundo plano (nem log): roda direto e espera
      if not sync_tried and not last_prog and now - t0 > 8 and not has_log then
        sync_tried = true
        ui.label = "Rodando direto (o REAPER fica parado até terminar)..."
        ui_frame({ sub = sub, diag = diag })
        run_wait(cmd, 900000)
      end
      local ff = io.open(base .. ".fim.txt", "r")
      if ff then
        local status = ff:read("l") or ""
        ff:close()
        if status ~= "ok" then
          fail({ "A análise não funcionou.", (status:gsub("^Error: ", "")), log_tail() })
        else
          res = M.parse(out)
          cleanup()
          if not res or #res.marks < 8 or not res.down_t then
            fail({ "Poucas batidas foram detectadas nesta música." })
          else
            ui.mode, ui.bpm = "ready", res.bpm
            ui.follow = false
            ui.parts = nil
          end
        end
      elseif now - seen > 120 or (not last_prog and now - t0 > 40) then
        fail({ "O motor de análise não respondeu.", "Comando: " .. cmd:sub(1, 260), log_tail() })
      end
    else
      local act = ui_frame({ sub = sub, res = res })
      if act == "close" then gfx.quit(); return end
      if act == "apply" then
        local bpm = ui.bpm
        if not bpm or bpm < 30 or bpm > 300 then return msg("BPM inválido.") end
        local use = res
        if ui.follow and ui.parts then
          local sg = {}
          for i, pt in ipairs(ui.parts) do sg[i] = { t = pt.t, bpm = ui.segbpm[i] or pt.det } end
          use = setmetatable({ segs = sg }, { __index = res })
        end
        local wg, wc = ui.gps and #res.secs > 0, ui.click
        if wg or wc then
          ui.mode, ui.pct, ui.label = "analyze", 55, "Criando as faixas de GPS e Click..."
          ui.shown, ui.last_t = 55, nil
          ui_frame({ sub = sub, diag = nil })
        end
        local _, _, em = apply(item, take, use, bpm, ui.sections_on and #res.secs > 0, ui.follow, function(plan)
          if not (wg or wc) then return nil end
          local err = make_guides(plan, res, item, py, res_dir, title, wg, wc)
          return err
        end, ui.quant)
        gfx.quit()
        if em then msg(em) end
        return
      end
    end
    r.defer(loop)
  end
  loop()
end

main()
