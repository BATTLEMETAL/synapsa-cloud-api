// Azure Container Apps + Key Vault + Managed Identity baseline for Synapsa Cloud API.
// RBAC roles required after deployment (assign to Container App principalId):
// - Cognitive Services OpenAI User (scope: Azure OpenAI resource)
// - Key Vault Secrets User (scope: Key Vault)
// - Search Index Data Reader (scope: Azure AI Search, if using azure_ai_search)

@description('Azure region for all resources (EU data residency)')
param location string = 'westeurope'

@description('Container image URI (e.g. myacr.azurecr.io/synapsa-cloud-api:v3.0.0)')
param containerImage string

@description('Azure OpenAI endpoint URL')
param azureOpenAiEndpoint string

@description('Azure OpenAI chat deployment name')
param azureOpenAiDeployment string = 'gpt-4o-mini'

@description('Vector store provider: azure_ai_search | pinecone | local_json')
@allowed([
  'azure_ai_search'
  'pinecone'
  'local_json'
])
param vectorStoreProvider string = 'local_json'

@description('Optional Azure AI Search endpoint URL')
param azureSearchEndpoint string = ''

@description('Unique suffix for globally unique Key Vault name')
param uniqueSuffix string = uniqueString(resourceGroup().id)

var appName = 'synapsa-cloud-api'
var logAnalyticsName = 'law-synapsa-${uniqueSuffix}'
var containerEnvName = 'cae-synapsa-${uniqueSuffix}'
var keyVaultName = take('kv-synapsa-${uniqueSuffix}', 24)

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: logAnalyticsName
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: keyVaultName
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

resource containerEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: containerEnvName
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
  }
}

resource containerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    managedEnvironmentId: containerEnv.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        allowInsecure: false
      }
    }
    template: {
      containers: [
        {
          name: appName
          image: containerImage
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: [
            { name: 'PORT', value: '8000' }
            { name: 'HOSTING_ENV', value: 'Azure Container Apps' }
            { name: 'LLM_PROVIDER', value: 'azure_openai' }
            { name: 'AZURE_USE_MANAGED_IDENTITY', value: 'true' }
            { name: 'AZURE_OPENAI_ENDPOINT', value: azureOpenAiEndpoint }
            { name: 'AZURE_OPENAI_DEPLOYMENT', value: azureOpenAiDeployment }
            { name: 'AZURE_OPENAI_API_VERSION', value: '2024-10-21' }
            { name: 'VECTOR_STORE_PROVIDER', value: vectorStoreProvider }
            { name: 'AZURE_SEARCH_ENDPOINT', value: azureSearchEndpoint }
            { name: 'AZURE_KEY_VAULT_URL', value: keyVault.properties.vaultUri }
            { name: 'PII_REDACTION_ENABLED', value: 'true' }
          ]
          probes: [
            {
              type: 'Liveness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 10
              periodSeconds: 30
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/ready'
                port: 8000
              }
              initialDelaySeconds: 5
              periodSeconds: 15
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 5
      }
    }
  }
}

output appUrl string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output principalId string = containerApp.identity.principalId
output keyVaultUri string = keyVault.properties.vaultUri
