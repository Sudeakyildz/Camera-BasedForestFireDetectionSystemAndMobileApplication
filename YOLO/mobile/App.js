import React, { useState } from 'react';
import { SafeAreaView, View, Text, TextInput, Button, StyleSheet } from 'react-native';
import { WebView } from 'react-native-webview';

export default function App() {
  const [url, setUrl] = useState('http://10.118.1.154:8000/');
  const [current, setCurrent] = useState(url);
  const [status, setStatus] = useState('Hazır');
  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>Forest Fire Detection</Text>
        <Text style={styles.status}>Durum: {status}</Text>
      </View>
      <View style={styles.controls}>
        <TextInput style={styles.input} value={url} onChangeText={setUrl} placeholder="http://IP:8000/" />
        <Button title="Bağlan" onPress={() => setCurrent(url)} />
      </View>
      <WebView
        source={{ uri: current }}
        onLoad={() => setStatus('Bağlandı')}
        onError={() => setStatus('Bağlantı hatası')}
        style={styles.webview}
        javaScriptEnabled
        domStorageEnabled
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#111' },
  header: { padding: 12, backgroundColor: '#222', borderBottomWidth: 1, borderBottomColor: '#333' },
  title: { color: '#eee', fontSize: 18, fontWeight: '600' },
  status: { color: '#ccc', marginTop: 4 },
  controls: { flexDirection: 'row', alignItems: 'center', padding: 8, gap: 8 },
  input: { flex: 1, backgroundColor: '#fff', borderRadius: 4, paddingHorizontal: 8, height: 40 },
  webview: { flex: 1 }
});
