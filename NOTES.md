# Trappy — changelog

## 2026-12-20 — session avec Copilot

### Changements appliqués

- **Site URL pour tokens** : `_prepare_token` utilise le site publié dans la session courante comme `project_url` au lieu de `trappist.land` par défaut
- **Persistance des assets** : assets sauvegardés sur disque (`data/assets.json`), survivent aux redémarrages
- **LLM_MODEL obligatoire** : plus de modèle codé en dur dans `config.py`, doit être set dans `.env`
- **remove_background** : le prompt dit au LLM de ne jamais l'appeler automatiquement, toujours demander l'utilisateur
- **brain.py** : correction d'un bug où une réponse HTTP 200 avec un corps d'erreur ne levait pas `LLMError`
- **New session** : efface aussi le site publié (rmtree sur `sites/<chat_id>/`) pour un vrai fresh start
- **Sync avec TrappistAI** : 26 outils (ajout de `get_cspr_price`, `get_token_holders`, `transfer_cspr`, `track_deploy`, `find_token`, flux Ghostminter Mini App)
- **Retrait du nom du modèle** : plus aucune référence au nom du modèle dans le code public (commentaires, tests, .env.example)
- **Retrait de llm/chat x402** : TrappistAI ne vend plus de LLM en x402 (endpoint retiré du backend, le bot utilise OpenRouter directement)

### Prompt système

Le prompt original est dans `prompt.txt` (brouillon, hors repo). La version active est dans `trappy/agent.py` (`_DEFAULT_SYSTEM_PROMPT`) et peut être override par `TRAPPY_SYSTEM_PROMPT` env var sur Render.

### Repos

- **UnrealNFT/Trappy** — le bot Telegram (ce repo)
- **UnrealNFT/TrappistAI** — le backend API x402 (images, musique, vidéo, 3D, tokens, remove_bg)

### Déploiement

Render déploie depuis `main` sur push. Variables d'env à configurer sur Render :
- `LLM_MODEL` — le modèle OpenRouter (obligatoire)
- `TRAPPY_SYSTEM_PROMPT` — le prompt système (optionnel, sinon utilise `_DEFAULT_SYSTEM_PROMPT`)
- `OPENROUTER_API_KEY` — clé API OpenRouter
- `TELEGRAM_BOT_TOKEN`, `ALLOWED_USER_IDS`, `CASPER_PRIVATE_KEY` ou `CASPER_KEY_PATH`