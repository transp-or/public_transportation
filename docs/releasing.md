# GitHub checks and PyPI releases

## On each push

The [Tests workflow](../.github/workflows/tests.yml) runs tox on Linux x64,
macOS Apple Silicon, and Windows x64, using Python 3.12, 3.13, 3.14, and 3.15
on each platform. It also runs for pull requests. CI requires each interpreter,
installs the Parquet extra, enables the three opt-in acceptance tests, and
installs Node.js for the viewer JavaScript check. Tox resolves its test
dependencies with pip; this workflow does not use the local uv lockfile.

GitHub starts these jobs when commits are pushed. A local commit by itself
does not trigger GitHub Actions.

On Windows, memory guards read current or peak process working-set bytes
from the operating system. The Windows jobs remain required for release;
check the native Windows tox results before publishing.

## One-time setup

1. In GitHub, create an environment named `pypi` in **Settings → Environments**.
   If available, require a release reviewer and restrict deployments to approved
   release tags.
2. In PyPI, add a [pending GitHub Trusted Publisher for the first upload](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   If the project already exists in your account, add the publisher under its
   project settings instead. Use these exact settings:
   - PyPI project name: `public-transportation`
   - GitHub owner: `transp-or`
   - Repository: `public_transportation`
   - Workflow filename: `publish-pypi.yml`
   - Environment: `pypi`

No PyPI API token or GitHub repository secret is needed. Only the publish job
requests the short-lived publishing identity.

## Publish a release

1. Land the workflows and release contents on the default branch. Confirm that
   all 12 jobs are green on the release commit and that the version and
   [release notes](source/release_notes.md) are final.
2. Tag that commit with the package version, for example `v1.0.0`. Create a
   GitHub Release for the tag and keep it a draft until ready to upload.
3. Publish the GitHub Release as a regular release. The
   [publish workflow](../.github/workflows/publish-pypi.yml) reruns the entire
   tox matrix on the tagged commit. It also checks that the tag matches the
   package version, builds a wheel and source distribution, and verifies both
   with `twine check --strict`. It sends only those verified artifacts to
   PyPI, after both the tests and build jobs succeed and any configured
   environment approval is granted.

A pushed tag alone, a draft release, or a GitHub Release marked as a
pre-release does not upload anything to production PyPI.
