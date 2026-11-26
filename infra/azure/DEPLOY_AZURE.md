# Deploying Synapsa Cloud API to Azure Container Apps (EU / Banking Profile)

This guide deploys the API in an EU region (`westeurope` / `swedencentral`) with **zero hardcoded API keys**:
- Authentication to Azure OpenAI and Key Vault uses **System-Assigned Managed Identity** (`DefaultAzureCredential`).
- Sensitive invoice fields (IBAN/NRB, PESEL, email, phone) are masked locally in `pii_guard.py` before reaching any external LLM.
- Container Apps scales down to `0` replicas when idle (`minReplicas: 0`) to fit within Azure Free credits ($200 for 30 days).

---

## 1. Prerequisites
- Azure CLI (`az`) installed and authenticated: `az login`
- An Azure subscription (Azure Free Account works)

## 2. Create Resource Group & Azure OpenAI (EU)
```bash
RG="rg-synapsa-ai"
LOC="westeurope"
AOAI_LOC="swedencentral"

az group create --name $RG --location $LOC

az cognitiveservices account create \
  --name aoai-synapsa-demo \
  --resource-group $RG \
  --location $AOAI_LOC \
  --kind OpenAI \
  --sku S0

az cognitiveservices account deployment create \
  --name aoai-synapsa-demo \
  --resource-group $RG \
  --deployment-name gpt-4o-mini \
  --model-name gpt-4o-mini \
  --model-version "2024-07-18" \
  --model-format OpenAI \
  --sku-capacity 10 \
  --sku-name Standard
```

## 3. Build & Deploy Container App from Local Source
```bash
az containerapp up \
  --name synapsa-cloud-api \
  --resource-group $RG \
  --location $LOC \
  --source . \
  --ingress external \
  --target-port 8000
```

Or deploy via the Bicep template (`infra/azure/main.bicep`):
```bash
az deployment group create \
  --resource-group $RG \
  --template-file infra/azure/main.bicep \
  --parameters containerImage="<ACR_NAME>.azurecr.io/synapsa-cloud-api:v3.0.0" \
               azureOpenAiEndpoint="https://aoai-synapsa-demo.openai.azure.com/" \
               vectorStoreProvider="local_json"
```

## 4. Enable Managed Identity & Assign RBAC Roles (Zero Keys)
```bash
PRINCIPAL_ID=$(az containerapp identity assign \
  --name synapsa-cloud-api \
  --resource-group $RG \
  --system-assigned \
  --query principalId -o tsv)

AOAI_ID=$(az cognitiveservices account show \
  --name aoai-synapsa-demo \
  --resource-group $RG \
  --query id -o tsv)

az role assignment create \
  --assignee $PRINCIPAL_ID \
  --role "Cognitive Services OpenAI User" \
  --scope $AOAI_ID
```

Set runtime environment variables on the Container App:
```bash
az containerapp update \
  --name synapsa-cloud-api \
  --resource-group $RG \
  --set-env-vars \
    HOSTING_ENV="Azure Container Apps" \
    LLM_PROVIDER="azure_openai" \
    AZURE_USE_MANAGED_IDENTITY="true" \
    AZURE_OPENAI_ENDPOINT="https://aoai-synapsa-demo.openai.azure.com/" \
    AZURE_OPENAI_DEPLOYMENT="gpt-4o-mini" \
    VECTOR_STORE_PROVIDER="local_json" \
    PII_REDACTION_ENABLED="true"
```

## 5. Verify Endpoints
```bash
FQDN=$(az containerapp show --name synapsa-cloud-api --resource-group $RG --query properties.configuration.ingress.fqdn -o tsv)
curl "https://$FQDN/health"
curl "https://$FQDN/ready"
curl -X POST "https://$FQDN/audit/invoice" -F "file=@test_invoice.txt"
```

## 6. Clean Up (Keep Cost = 0 PLN after Demo/Testing)
```bash
az group delete --name $RG --yes --no-wait
```
