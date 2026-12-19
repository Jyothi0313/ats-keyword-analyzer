import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

import app


class TestAtsAnalyzer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_scans.db"
        self.conn = app.init_db(self.db_path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_tfidf_and_missing_keywords(self):
        resume = "B.E. CS student skilled in Python, SQL, MySQL, HTML, CSS, JavaScript, and GenAI content workflows."
        jd = "Looking for a Python, SQL, and Social Media Marketing intern with Canva and Meta Ads skills."
        res = app.analyze_match(resume, jd)
        self.assertIn("python", res["matched_keywords"])
        self.assertIn("sql", res["matched_keywords"])
        self.assertIn("canva", res["missing_keywords"])
        self.assertGreater(res["match_score_pct"], 0)
        self.assertLessEqual(res["match_score_pct"], 100)

    def test_http_analyze_and_history(self):
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(self.conn))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            req = Request(
                f"http://127.0.0.1:{port}/api/analyze",
                data=json.dumps(
                    {
                        "job_title": "AI Marketing Intern",
                        "company": "DemoCo",
                        "resume_text": "Python SQL Social Media Marketing Reels Canva",
                        "jd_text": "Python SQL Social Media Marketing Canva Meta Ads",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertGreater(data["match_score_pct"], 50)

            with urlopen(f"http://127.0.0.1:{port}/api/history") as resp:
                hist = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(hist["scans"]), 1)
                self.assertEqual(hist["scans"][0]["company"], "DemoCo")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
