# amirsojoodi.github.io

Personal website, built with Jekyll on [AcademicPages](https://academicpages.github.io/) (a fork of [Minimal Mistakes](https://mmistakes.github.io/minimal-mistakes/), MIT licensed — see `LICENSE`). A GitHub Actions workflow (`.github/workflows/pages.yml`) builds and deploys it on every push to `master`.

## Run locally

Needs only Docker. From the repo root:

```bash
docker run --rm --name amirsite-serve \
  -e JEKYLL_ENV=production -e JEKYLL_NO_BUNDLER_REQUIRE=true \
  -v "$PWD":/srv/jekyll -p 4000:4000 jekyll/jekyll:pages \
  jekyll serve --config _config.yml,_config.dev.yml -H 0.0.0.0 --watch --force_polling
```

Open **http://localhost:4000** (exactly that; `127.0.0.1` or opening `_site/*.html` directly shows unstyled pages, because asset links are absolute `localhost:4000` URLs).

- Saving a file rebuilds the site; refresh the browser to see it. Changes to `_config.yml` need a restart.
- Stop with `docker stop amirsite-serve` (or Ctrl+C).
- Why the flags: `JEKYLL_ENV=production` stops `jekyll serve` from rewriting the site URL to `0.0.0.0`; `JEKYLL_NO_BUNDLER_REQUIRE` skips the Gemfile; `--force_polling` makes file watching work under WSL.

## Where things live

| What                              | Where                                                                                                                                                     |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Posts                             | `_posts/` (files for posts under `files/Posts/`)                                                                                                          |
| Publications, talks, teaching, CV | `_pages/`                                                                                                                                                 |
| Navigation bar                    | `_data/navigation.yml`                                                                                                                                    |
| Site settings, author profile     | `_config.yml`                                                                                                                                             |
| Light / dark colours              | `_sass/_theme.scss`                                                                                                                                       |
| Weeks page                        | Built at deploy time from the [`life-in-weeks`](https://github.com/amirsojoodi/life-in-weeks) repo, not stored here (`weeks/` is git-ignored). See below. |

## Updating the weeks page

Pushing to `life-in-weeks` does **not** redeploy this site. After a change there, run the "Deploy site" workflow (Actions tab -> Run workflow) or:

```bash
gh workflow run pages.yml -R amirsojoodi/amirsojoodi.github.io
```

Any push to this repo also redeploys and picks up the latest `life-in-weeks`.
