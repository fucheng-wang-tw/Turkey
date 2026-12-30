# Deploy with Docker and Cloudflare Tunnel

`docker-compose.yml` runs two containers:

- `turkey`: the bot. It has no port on the host.
- `cloudflared`: the tunnel, which passes requests from the internet to the bot.

You need Docker with Compose, and a domain on Cloudflare.

## First deploy

1. Create `.env` as described in the [README](README.md#2-configure-environment).
   In a container, `localhost` is the container itself, so to use an API on the
   host, give the host's LAN address:

   ```bash
   ANTHROPIC_BASE_URL=http://192.168.1.10:12000
   ```

2. In the Cloudflare dashboard, create a tunnel and add its token to `.env`.
   Anyone with the token can run the tunnel, so keep it secret.

   ```bash
   TUNNEL_TOKEN=eyJ...
   ```

3. In the tunnel, add a route (published application) for your hostname, with the
   service `http://turkey:7777`. Use the name `turkey`, not `localhost`.

4. Start it:

   ```bash
   docker compose up -d --build
   ```

5. Check it. This should show `"status":"running"`:

   ```bash
   curl https://<hostname>/
   ```

6. In the LINE Developers Console, set the webhook URL to
   `https://<hostname>/callback` and press **Verify**.

## Update

Run this after any change to the code, `config.yaml` or `.env`. The bot is down for
a few seconds and forgets the recent chat, which it keeps only in memory.

```bash
docker compose up -d --build
```

## Everyday commands

```bash
docker compose ps                  # turkey should be "healthy"
docker compose logs -f turkey      # the bot's log; it isn't written to a file
docker compose logs -f cloudflared
docker compose down                # stop; otherwise it restarts with the host
```

## Moving a hostname from another tunnel

The hostname's DNS record may still point to the old tunnel, even after you add the
route to the new one or delete the old one. In the domain's **DNS > Records**, set
the target of its CNAME to `<new tunnel ID>.cfargotunnel.com`, with the proxy on.

Stop the old bot and its tunnel only once the new one answers. Two `cloudflared`
with the same token share the traffic, so don't run an old one next to this one.

## Troubleshooting

| Problem | Likely cause |
|---|---|
| Error 1033 (HTTP 530) | The hostname points to a tunnel that isn't running. Check `docker compose ps`, then the DNS record (see above) |
| HTTP 502 | The tunnel works, but can't reach the bot. The service must be `http://turkey:7777` |
| `set it in .env` | `TUNNEL_TOKEN` is missing from `.env` |
| `turkey` keeps restarting | A setting is missing or wrong. See `docker compose logs turkey` |
| `Invalid signature` in the log | `LINE_CHANNEL_SECRET` is wrong, or the request didn't come from LINE |
| The bot replies with `error_message` | The LLM failed. See the log, and check that the container can reach the API |
