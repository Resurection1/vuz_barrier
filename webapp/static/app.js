const $ = id => document.getElementById(id);
let offset = 0, busy = false, ready = false;
const pageSize = 10;
const percent = n => `${Math.round(n * 100)}%`;
const seconds = ms => `${(ms / 1000).toFixed(2)} с`;
function showError(message) { $('error').textContent = message; $('error').hidden = !message; }
async function jsonResponse(response) {
  let value;
  try { value = await response.json(); } catch { throw new Error('Сервер вернул некорректный ответ. Проверьте терминал сервера.'); }
  if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Проверьте файл и параметры запроса.');
  return value;
}
async function health() {
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    ready = response.ok && data.status === 'ready';
    $('health').textContent = ready ? 'Модель готова' : 'Модель недоступна';
    $('health').className = `badge ${ready ? 'ready' : 'failed'}`;
    if (!ready) showError(data.detail || 'Модель недоступна.');
  } catch { ready = false; $('health').textContent = 'Нет связи с сервером'; showError('Не удалось подключиться к серверу.'); }
  $('process').disabled = !ready || busy;
}
function selectedFile() {
  const file = $('file').files[0];
  $('filename').textContent = file ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} МБ` : 'Файл не выбран';
}
$('file').addEventListener('change', selectedFile);
$('confidence').addEventListener('input', () => { $('confidence-value').textContent = `${$('confidence').value}%`; });
for (const event of ['dragenter', 'dragover']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.add('drag'); });
for (const event of ['dragleave', 'drop']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.remove('drag'); });
$('dropzone').addEventListener('drop', e => {
  if (busy || !e.dataTransfer.files.length) return;
  const transfer = new DataTransfer(); transfer.items.add(e.dataTransfer.files[0]);
  $('file').files = transfer.files; selectedFile();
});
function showResult(data) {
  $('empty').hidden = true; $('result').hidden = false;
  $('result-status').textContent = data.found ? 'Шлагбаум обнаружен' : 'Шлагбаум не обнаружен';
  $('result-status').className = `badge ${data.found ? 'ready' : ''}`;
  $('result-video').pause(); $('result-video').removeAttribute('src'); $('result-video').load();
  const video = data.kind === 'video';
  $('result-video').hidden = !video; $('result-image').hidden = video;
  if (video) { $('result-video').src = data.result_url; $('result-video').poster = data.preview_url; }
  else $('result-image').src = data.result_url;
  $('count-label').textContent = video ? 'Максимум в кадре' : 'Шлагбаумов';
  $('count').textContent = data.count;
  $('best').textContent = data.found ? percent(data.best_confidence) : '—';
  $('timing').textContent = seconds(data.processing_ms);
  $('result-note').textContent = video
    ? `${data.filename}. Кадров со шлагбаумом: ${data.frames_with_barrier} из ${data.frames_processed}. Повторные появления не считаются уникальными объектами. Видео без звука.`
    : `${data.filename}. ${data.width} × ${data.height} пикселей. Порог: ${percent(data.confidence_threshold)}.`;
  $('download').href = `${data.result_url}?download=true`; $('export-one').href = data.export_url;
}
$('upload-form').addEventListener('submit', async e => {
  e.preventDefault(); if (busy) return;
  const file = $('file').files[0];
  if (!file) return showError('Выберите файл для анализа.');
  if (file.size > 50 * 1024 * 1024) return showError('Максимальный размер файла — 50 МБ.');
  if (!file.size) return showError('Выбран пустой файл.');
  showError(''); busy = true; $('process').disabled = true; $('file').disabled = true; $('confidence').disabled = true;
  $('result').hidden = true; $('empty').hidden = false; $('result-video').pause();
  $('result-status').textContent = 'Обработка…'; $('process').textContent = 'Обработка…';
  $('progress').textContent = 'Загрузка и анализ файла. Видео на CPU может обрабатываться несколько минут.';
  const form = new FormData(); form.append('file', file); form.append('confidence', Number($('confidence').value) / 100);
  try { showResult(await jsonResponse(await fetch('/api/process', { method: 'POST', body: form }))); }
  catch (error) { showError(error.message); $('result-status').textContent = 'Ошибка обработки'; }
  finally {
    busy = false; $('process').disabled = !ready; $('file').disabled = false; $('confidence').disabled = false;
    $('process').textContent = 'Запустить обработку'; $('progress').textContent = ''; offset = 0; await history();
  }
});
function cell(text) { const td = document.createElement('td'); td.textContent = text; return td; }
async function history() {
  try {
    const data = await jsonResponse(await fetch(`/api/history?limit=${pageSize}&offset=${offset}`));
    $('history-body').replaceChildren();
    if (!data.items.length) {
      const tr = document.createElement('tr'), td = cell('История пока пуста. Загрузите первый файл.'); td.colSpan = 5; tr.append(td); $('history-body').append(tr);
    }
    for (const item of data.items) {
      const tr = document.createElement('tr'), name = cell(item.filename), date = document.createElement('small');
      date.textContent = new Date(item.created_at).toLocaleString('ru-RU'); name.append(date); tr.append(name);
      tr.append(cell(item.kind === 'video' ? 'Видео' : item.kind === 'image' ? 'Фото' : 'Файл'));
      const status = cell(item.status === 'error' ? 'Ошибка' : item.status === 'processing' ? 'Обработка…' : item.found ? `Найдено: ${item.count}${item.kind === 'video' ? ' макс./кадр' : ''}` : 'Не обнаружен');
      if (item.error) { const detail = document.createElement('small'); detail.textContent = item.error; status.append(detail); }
      tr.append(status, cell(item.processing_ms != null ? seconds(item.processing_ms) : '—'));
      const actions = cell('');
      if (item.status === 'done') {
        const open = document.createElement('button'); open.textContent = 'Открыть'; open.className = 'secondary';
        open.addEventListener('click', async () => {
          if (busy) return showError('Дождитесь завершения текущей обработки.');
          try { showError(''); showResult(await jsonResponse(await fetch(`/api/history/${item.id}`))); document.querySelector('.result-panel').scrollIntoView({ block: 'start' }); }
          catch (e) { showError(e.message); }
        });
        actions.append(open);
      }
      const excel = document.createElement('a'); excel.textContent = 'Excel'; excel.href = `/api/history/${item.id}/export.xlsx`; actions.append(excel); tr.append(actions); $('history-body').append(tr);
    }
    $('page-info').textContent = data.total ? `${offset + 1}–${Math.min(offset + pageSize, data.total)} из ${data.total}` : '0 запросов';
    $('prev').disabled = offset === 0; $('next').disabled = offset + pageSize >= data.total;
  } catch (e) { showError(`Не удалось загрузить историю: ${e.message}`); }
}
$('prev').addEventListener('click', () => { offset = Math.max(0, offset - pageSize); history(); });
$('next').addEventListener('click', () => { offset += pageSize; history(); });
health(); history();
