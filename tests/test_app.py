from io import BytesIO
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from webapp.config import Settings, ROOT
from webapp.detector import Detector
from webapp.main import create_app

@pytest.fixture(scope='module')
def detector():
    model = Detector(Settings())
    model.load()
    return model

@pytest.fixture
def client(tmp_path, detector):
    original_load = detector.load
    detector.load = lambda: None
    with TestClient(create_app(Settings(data_dir=tmp_path), detector)) as c:
        yield c
    detector.load = original_load


def send_image(client, name='images (90).jpg', data=None):
    data = data if data is not None else (ROOT / 'dataset/images/val/images (90).jpg').read_bytes()
    return client.post('/api/process', files={'file': (name, data, 'image/jpeg')}, data={'confidence': '0.5'})


def test_image_pipeline_excel_and_persistence(client, tmp_path, detector):
    response = send_image(client, '=1+1.jpg')
    assert response.status_code == 201, response.text
    result = response.json()
    assert result['found'] and result['count'] == len(result['detections']) >= 1
    assert 0 < result['best_confidence'] <= 1 and result['processing_ms'] > 0
    media = client.get(result['result_url'])
    assert media.status_code == 200
    assert cv2.imdecode(np.frombuffer(media.content, np.uint8), cv2.IMREAD_COLOR) is not None
    book = load_workbook(BytesIO(client.get(result['export_url']).content))
    assert book['История']['C2'].value == "'=1+1.jpg"
    assert book['История']['G2'].value == result['count']
    assert book['Обнаружения'].max_row == result['count'] + 1
    assert book['Обнаружения']['F2'].value == result['detections'][0]['confidence']
    with TestClient(create_app(Settings(data_dir=tmp_path), detector)) as restarted:
        assert restarted.get('/api/history').json()['total'] == 1
        assert restarted.get(f"/api/history/{result['id']}").json()['found']
        assert restarted.get(result['result_url']).status_code == 200


def test_no_detection_and_threshold_validation(client):
    _, encoded = cv2.imencode('.png', np.zeros((240, 320, 3), np.uint8))
    result = send_image(client, 'blank.png', encoded.tobytes()).json()
    assert result['count'] == 0 and result['found'] is False and result['best_confidence'] == 0
    response = client.post('/api/process', files={'file': ('blank.png', encoded.tobytes())}, data={'confidence': '1.5'})
    assert response.status_code == 422


@pytest.mark.parametrize('name,data,status', [('bad.jpg', b'not-an-image', 400), ('empty.jpg', b'', 400), ('file.exe', b'abc', 415)])
def test_rejected_files_logged_without_orphans(client, tmp_path, name, data, status):
    assert send_image(client, name, data).status_code == status
    assert client.get('/api/history').json()['items'][0]['status'] == 'error'
    assert not list((tmp_path / 'uploads').iterdir())
    assert not list((tmp_path / 'results').iterdir())


def test_upload_limit(client, tmp_path):
    client.app.state.settings.max_upload_bytes = 5
    assert send_image(client, 'large.jpg', b'123456').status_code == 413
    assert not list((tmp_path / 'uploads').iterdir())


def test_busy(client, detector):
    with detector.session():
        assert send_image(client).status_code == 409
    assert send_image(client).status_code == 201


def test_video_pipeline(client, tmp_path):
    source = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 5, (320, 180))
    assert writer.isOpened()
    photo = cv2.imread(str(ROOT / 'dataset/images/val/images (90).jpg'))
    frame = cv2.resize(photo, (320, 180))
    for _ in range(5): writer.write(frame)
    writer.release()
    response = client.post('/api/process', files={'file': ('clip.avi', source.read_bytes(), 'video/x-msvideo')})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result['frames_processed'] == 5
    assert result['count'] == max(x['count'] for x in result['frames'])
    assert result['count_meaning'] == 'max_objects_in_one_frame' and result['audio_preserved'] is False
    output = tmp_path / 'download.mp4'
    output.write_bytes(client.get(result['result_url']).content)
    cap = cv2.VideoCapture(str(output)); frames = 0
    while cap.read()[0]: frames += 1
    cap.release()
    assert frames == 5
    assert client.get(result['preview_url']).status_code == 200
    wb = load_workbook(BytesIO(client.get(result['export_url']).content))
    assert wb['История']['K2'].value == 5
    assert wb['Обнаружения'].max_row == sum(f['count'] for f in result['frames']) + 1


def test_invalid_video_and_routes(client):
    assert send_image(client, 'broken.mp4', b'garbage').status_code == 400
    assert client.get('/api/history?limit=0').status_code == 422
    assert client.get('/api/history/not-an-id').status_code == 422
    assert client.get('/api/history/00000000-0000-0000-0000-000000000000').status_code == 404
    assert client.get('/').status_code == 200
    assert client.get('/openapi.json').status_code == 200
    assert client.get('/api/history/export.xlsx').status_code == 200


def test_missing_model(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, model_path=tmp_path/'missing.pt'))) as client:
        assert client.get('/api/health').status_code == 503
        assert send_image(client).status_code == 503
        assert client.get('/api/history').json()['items'][0]['status'] == 'error'
