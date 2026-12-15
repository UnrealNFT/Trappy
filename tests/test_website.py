"""The website: the model's page is cleaned of anything that runs code, saved, sent, and published to Netlify."""

import itertools

import httpx
import pytest

from trappy import casper, website
from trappy.config import Settings
from trappy.token_flow import TrustedPrograms
from trappy.tools import TOOLS, Toolbox

PAGE = "<!DOCTYPE html><html><head><title>Apocalips</title><style>body{}</style></head><body><h1>Hi</h1></body></html>"


def test_clean_html_strips_everything_that_runs_code():
    dirty = ('Here you go:\n```html\n<!DOCTYPE html><html><body onload="x()"><script>steal()</script>'
             '<a href="javascript:evil()">a</a><img src=x onerror=y()><script src="https://e.example/a.js"/></body></html>\n```')
    html = website.clean_html(dirty)
    assert html.startswith("<!DOCTYPE html>") and html.endswith("</html>")
    for bad in ("<script", "steal", "onload", "onerror", "javascript:"):
        assert bad not in html.lower()


def test_clean_html_refuses_a_cut_off_or_missing_page():
    with pytest.raises(website.WebsiteError):
        website.clean_html("<!DOCTYPE html><html><body>cut off")
    with pytest.raises(website.WebsiteError):
        website.clean_html("Sorry, I cannot do that")


def netlify(calls, deploy_states=("ready",), create_status=201):
    states = itertools.cycle(deploy_states)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers["authorization"]))
        if request.url.path == "/api/v1/sites":
            if create_status != 201:
                return httpx.Response(create_status, json={})
            return httpx.Response(201, json={"id": "site1", "ssl_url": "https://apocalips-ab12.netlify.app"})
        if request.url.path == "/api/v1/sites/site1/deploys":
            assert request.headers["content-type"] == "application/zip" and request.content[:2] == b"PK"
            return httpx.Response(200, json={"id": "d1", "state": next(states)})
        return httpx.Response(200, json={"id": "d1", "state": next(states), "ssl_url": "https://apocalips-ab12.netlify.app"})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_netlify_creates_the_site_once_then_reuses_it(monkeypatch):
    calls = []
    http = netlify(calls)
    first = await website.Netlify("tok", http).publish(website.Site(PAGE), "Apocalips")
    assert first.url == "https://apocalips-ab12.netlify.app" and first.netlify_site_id == "site1"
    assert calls[0][:2] == ("POST", "/api/v1/sites") and calls[0][2] == "Bearer tok"

    calls.clear()
    await website.Netlify("tok", http).publish(first, "Apocalips")
    assert [c[1] for c in calls] == ["/api/v1/sites/site1/deploys"]  # no new site


async def test_netlify_errors_are_readable():
    with pytest.raises(website.WebsiteError, match="NETLIFY_TOKEN"):
        await website.Netlify("bad", netlify([], create_status=401)).publish(website.Site(PAGE), "x")
    with pytest.raises(website.WebsiteError, match="could not publish"):
        await website.Netlify("t", netlify([], deploy_states=("error",))).publish(website.Site(PAGE), "x")


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    async def chat(self, messages, tools, max_tokens=3000):
        self.prompts.append((messages, tools))
        return {"content": self.answers.pop(0)}


class Chat:
    def __init__(self):
        self.said, self.docs = [], []

    async def say(self, text):
        self.said.append(text)

    async def document(self, path, caption=""):
        self.docs.append(path)


def make_box(tmp_path, llm, token="", http=None):
    settings = Settings("t", frozenset({1}), "https://api", "k", None, "llm", "https://llm", "m", "testnet",
                        0.05, 1.0, tmp_path, token)
    client = type("C", (), {"http": http})()
    return Toolbox(settings, casper.load_key("11" * 32), client, TrustedPrograms(tmp_path / "t.json"),
                   lambda chat_id: "testnet", llm=llm)


async def test_write_then_modify_then_publish(tmp_path):
    llm = FakeLLM(PAGE, PAGE.replace("Hi", "Hello"))
    box, chat = make_box(tmp_path, llm, "tok", netlify([])), Chat()

    done = await box.run("write_website", {"instructions": "apocalyptic cartoon site"}, chat_id=7, user_id=1, chat=chat)
    assert done["sent_to_user"] and chat.docs and llm.prompts[0][1] == []  # a plain completion, no tools

    await box.run("write_website", {"instructions": "say Hello instead", "modify": True}, chat_id=7, user_id=1, chat=chat)
    assert "<h1>Hi</h1>" in llm.prompts[1][0][1]["content"]  # the model got the current page
    assert "Hello" in box.sites.load(7).html

    published = await box.run("publish_website", {}, chat_id=7, user_id=1, chat=chat)
    assert published["url"] == "https://apocalips-ab12.netlify.app" and "online" in chat.said[-1]
    assert box.sites.load(7).netlify_site_id == "site1"  # remembered: the next publication updates the same site


async def test_publish_needs_a_token_and_a_site(tmp_path):
    chat = Chat()
    no_token = await make_box(tmp_path, FakeLLM()).run("publish_website", {}, chat_id=7, user_id=1, chat=chat)
    assert "NETLIFY_TOKEN" in no_token["error"]
    no_site = await make_box(tmp_path, FakeLLM(), "tok").run("publish_website", {}, chat_id=7, user_id=1, chat=chat)
    assert "no website" in no_site["error"]


async def test_a_bad_model_answer_is_an_error_not_a_crash(tmp_path):
    box = make_box(tmp_path, FakeLLM("I refuse"))
    result = await box.run("write_website", {"instructions": "a site about cats"}, chat_id=7, user_id=1, chat=Chat())
    assert "error" in result and box.sites.load(7) is None


def test_website_tools_take_no_url_or_credentials():
    for tool in TOOLS:
        assert not set(tool["function"]["parameters"]["properties"]) & {"token", "netlify", "url", "site_id"}
