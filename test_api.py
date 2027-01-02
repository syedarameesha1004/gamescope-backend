from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_api_is_running():
    answer = client.get("/api/health")
    assert answer.status_code == 200


def test_summary_counts_the_clean_games():
    data = client.get("/api/summary").json()
    assert data["total_games"] == 16443
    assert data["genres"] == 12


def test_filters_change_the_games():
    data = client.get("/api/games?genre=Racing&platform=Wii").json()
    assert data["total"] == 91
    assert all(game["Genre"] == "Racing" for game in data["games"])


def test_games_can_be_sorted():
    oldest = client.get("/api/games?sort=Year_of_Release&order=asc").json()
    assert oldest["total"] == 16443
    assert oldest["games"][0]["Year_of_Release"] == 1980

    data = client.get("/api/games?genre=Racing&sort=Name&order=desc").json()
    names = [game["Name"].lower() for game in data["games"]]
    assert names == sorted(names, reverse=True)

    assert client.get("/api/games?sort=Publisher").status_code == 422


def test_compare_adds_all_platforms():
    data = client.get("/api/compare?game1=Wii Sports&game2=Tetris").json()
    assert data[1]["Global_Sales"] == 35.84


def test_compare_says_when_a_game_is_missing():
    answer = client.get("/api/compare?game1=Not A Real Game&game2=Tetris")
    assert answer.status_code == 404


def test_prediction_is_a_positive_number():
    game = {"platform": "Wii", "genre": "Racing", "publisher": "Nintendo", "year": 2008}
    data = client.post("/api/predict", json=game).json()
    assert data["predicted_sales"] > 0


def test_prediction_refuses_a_wrong_year():
    game = {"platform": "Wii", "genre": "Racing", "publisher": "Nintendo", "year": "hello"}
    answer = client.post("/api/predict", json=game)
    assert answer.status_code == 422


def test_chatbot_finds_games_by_year():
    data = client.post("/api/chat", json={"question": "best selling barbie game of 2015"}).json()
    assert "Puppy Rescue" in data["answer"]
    assert len(data["sources"]) == 1