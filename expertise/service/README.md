# API Endpoints
Every `/expertise` endpoint except `/expertise/test` needs an `Authorization` header with a valid OpenReview token, and returns code `403` when the token is missing, expired or rejected by the OpenReview API. If the login expires while a job is running, log in again to check its status and get its results.

## `POST /expertise`
A valid request body has the following format:
```
{
  "name": string
  "entityA": {
  	"type": string,
	"memberOf": string,
	"id": string,
	"invitation": string,
	"expertise": {
		"exclusion": { "invitation": string }
	}
  },
  "entityB": {
  	"type": string,
	"memberOf": string,
	"id": string,
	"invitation": string,
	"expertise": {
		"exclusion": { "invitation": string }
	}
  },
  "model": {
  	"name": string,
	"sparseValue": int,
	"useTitle": boolean,
	"useAbstract": boolean,
	"scoreComputation": "avg" or "max",
	"skipSpecter": boolean
  }
}
```

Returns code `200` on successful job submission with: `{"jobId": "string"}`\
Returns code `400` if there was an error in the submitted config, including an empty or `null` group, paper, invitation or venue ID, an empty list of `reviewerIds` or `submissions`, and `reviewerIds` in `entityB`, which is only supported in `entityA`\
Returns code `403` if the caller cannot submit jobs, cannot read a group or paper named in the request, or owns nothing in the request\
Returns code `404` if a group or paper named in the request does not exist

No job is queued unless the response is `200`.

### Who can submit
Only members of the `active_venues` group, the Support group and superusers can submit jobs. Organizers must impersonate the venue itself with `client.impersonate(venue_id)`: a personal account or a subgroup of the venue, such as its program chairs, gets a `403`.

### What a venue can request
The caller must be able to read each group named in `memberOf` and each paper named in `id`. This also applies to Support and superusers.

A venue must also own at least one of the two entities, unless neither has an owner. Support and superusers are exempt.

| Input | Owner |
|---|---|
| `memberOf` | the group's `domain` |
| paper `id` | the note's `domain` |
| `invitation` | the invitation's `domain` |
| `withVenueid` | the calling venue, when the value is its ID or starts with its ID followed by `/`; otherwise another venue. In a comma-separated list, every value must belong to the calling venue |
| `reviewerIds`, inline `submissions` | none |

Expertise selection invitations do not count towards ownership.

## `GET /expertise/status`
This endpoint gets the status of a single job with the given `jobId`, sent as a query parameter: `/expertise/status?jobId=<job ID>`. Without it, the response lists every job submitted by the user, as `GET /expertise/status/all` does.

Returns the status, if any, that were submitted by the user and has the job id:
```
{
	"jobId": string,
	"name": string,
	"status": string,
	"description": string,
	"config": {...}
}
```

## `GET /expertise/status/all`
This endpoint gets the status of all jobs submitted by the user.

Returns a list of jobs, if any, that were submitted by the user and has the job id if provided:
```
{
  "results": [
      {
        "jobId": string,
        "name": string,
        "status": string,
        "description": string,
        "config": {...}
      }
  ]
}
```

## `GET /expertise/results`
This endpoint retrieves the results of a job with the matching job ID and optionally removes the scores from the server after retrieval. It reads these query parameters:
- `jobId`
- `deleteOnGet`: optional, `false` by default

Returns code `200` if the scores were successfully retrieved\
Returns code `404` if there were no scores found for the current job \
Returns code `403` if attempting to access a job that the user does not have access to

The scores are returned in the body of the response with the following format
```
{
  "results": {
      "submission": string,
      "user": string,
      "score": float
  }
}
```
# Interpreting Status and Descriptions
The API gives the user the ability to query the status of their job at several stages in processing. The following are the `(status, description)` pairs supported by the API:
1. **Initialized**: Server received config and allocated space
2. **Queued**: Job is waiting to start fetching OpenReview data
3. **Fetching Data**: Job is currently fetching data from OpenReview
4. **Queued for Expertise**: Job has assembled the data and is waiting in queue for the expertise model
5. **Running Expertise**: Job is running the selected expertise model to compute scores
6. **Completed**: Job is complete and the computed scores are ready

